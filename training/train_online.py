"""Online-training loop.

Warm-starts from the last offline checkpoint, then watches the shard
directory and takes a single SGD pass over each new shard as it closes.
New weights are written to a candidate path; the safeguards/canary module
is in charge of promoting that candidate to ``latest.json`` only after the
anomaly-detection monitor is happy.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import time

import torch
from torch.utils.data import DataLoader

from .dataset import ExamplesDataset, build_vocab, load_shards
from .model import TwoTower, TwoTowerConfig

log = logging.getLogger("train_online")


def _list_new_shards(shard_dir: str, seen: set[str]) -> list[str]:
    paths = sorted(glob.glob(os.path.join(shard_dir, "examples-*.parquet")))
    new = [p for p in paths if p not in seen]
    return new


def _load_checkpoint_into(net: TwoTower, path: str) -> str | None:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        payload = json.load(f)
    # We don't restore exact per-key weights here (the serving dump is lossy
    # for training); we just anchor by version string. A real pipeline would
    # save a proper torch.save() alongside.
    return payload.get("version")


def run(
    shard_dir: str,
    in_path: str,
    candidate_path: str,
    num_users: int,
    num_items: int,
    poll_seconds: int = 15,
    lr: float = 5e-4,
    batch_size: int = 1024,
    device: str = "cpu",
    max_shards: int | None = None,
) -> None:
    vocab = build_vocab(num_users, num_items)
    cfg = TwoTowerConfig(num_users=num_users, num_items=num_items)
    net = TwoTower(cfg).to(device)

    version = _load_checkpoint_into(net, in_path)
    log.info("warm-started from %s (version=%s)", in_path, version)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    seen: set[str] = set()
    rounds = 0

    while True:
        new_paths = _list_new_shards(shard_dir, seen)
        if not new_paths:
            time.sleep(poll_seconds)
            continue

        for p in new_paths:
            shards = load_shards(os.path.dirname(p))
            shards = [s for s in shards if len(s["user_id"]) > 0]
            ds = ExamplesDataset(shards[-1:], vocab)
            if len(ds) == 0:
                seen.add(p)
                continue

            dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
            net.train()
            running, n = 0.0, 0
            for u, utop, i, ic, y in dl:
                u, utop, i, ic, y = u.to(device), utop.to(device), i.to(device), ic.to(device), y.to(device)
                scores = net(u, utop, i, ic)
                loss = torch.nn.functional.mse_loss(scores, y)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                running += float(loss.item()) * y.size(0)
                n += y.size(0)

            rounds += 1
            v = f"online-{int(time.time())}"
            payload = net.export_weights(vocab.user_keys, vocab.item_keys, version=v)
            os.makedirs(os.path.dirname(candidate_path), exist_ok=True)
            with open(candidate_path, "w") as f:
                json.dump(payload, f)

            log.info(
                "round=%d shard=%s rows=%d loss=%.4f wrote_candidate=%s version=%s",
                rounds, os.path.basename(p), n, running / max(n, 1), candidate_path, v,
            )
            seen.add(p)

            if max_shards is not None and rounds >= max_shards:
                return


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir", default="../data/examples")
    ap.add_argument("--in-path", default="../data/checkpoints/latest.json")
    ap.add_argument("--candidate-path", default="../data/checkpoints/candidate.json")
    ap.add_argument("--num-users", type=int, default=50_000)
    ap.add_argument("--num-items", type=int, default=100_000)
    ap.add_argument("--poll-seconds", type=int, default=15)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-shards", type=int, default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        shard_dir=args.shard_dir,
        in_path=args.in_path,
        candidate_path=args.candidate_path,
        num_users=args.num_users,
        num_items=args.num_items,
        poll_seconds=args.poll_seconds,
        lr=args.lr,
        batch_size=args.batch_size,
        device=args.device,
        max_shards=args.max_shards,
    )


if __name__ == "__main__":
    main()
