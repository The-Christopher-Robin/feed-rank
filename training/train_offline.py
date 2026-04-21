"""Warm-start the two-tower on a batch of historical parquet shards.

Produces a checkpoint at ``data/checkpoints/latest.json`` that the Go serving
layer and the online-training loop both read.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from torch.utils.data import DataLoader

from .dataset import ExamplesDataset, build_vocab, load_shards
from .model import TwoTower, TwoTowerConfig


def _loss(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    # Regression on the INTERACTION_WEIGHTS table. MSE is fine for a demo;
    # a real pipeline would swap in sampled-softmax or pairwise hinge.
    return torch.nn.functional.mse_loss(scores, labels)


def run(
    shard_dir: str,
    out_path: str,
    num_users: int,
    num_items: int,
    epochs: int = 3,
    batch_size: int = 2048,
    lr: float = 1e-3,
    device: str = "cpu",
) -> dict:
    vocab = build_vocab(num_users, num_items)
    shards = load_shards(shard_dir)
    ds = ExamplesDataset(shards, vocab)
    if len(ds) == 0:
        raise SystemExit(f"no training rows found in {shard_dir}")

    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)

    cfg = TwoTowerConfig(num_users=num_users, num_items=num_items)
    net = TwoTower(cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)

    t0 = time.time()
    for epoch in range(epochs):
        net.train()
        running, n = 0.0, 0
        for u, utop, i, ic, y in dl:
            u, utop, i, ic, y = u.to(device), utop.to(device), i.to(device), ic.to(device), y.to(device)
            scores = net(u, utop, i, ic)
            loss = _loss(scores, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            running += float(loss.item()) * y.size(0)
            n += y.size(0)
        print(f"epoch {epoch} loss={running / max(n, 1):.4f} rows={n} elapsed={time.time() - t0:.1f}s")

    version = f"offline-{int(time.time())}"
    payload = net.export_weights(vocab.user_keys, vocab.item_keys, version=version)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f)
    print(f"wrote {out_path} version={version} items={len(payload['item_emb'])}")
    return {"version": version, "rows": len(ds)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir", default="../data/examples")
    ap.add_argument("--out", default="../data/checkpoints/latest.json")
    ap.add_argument("--num-users", type=int, default=50_000)
    ap.add_argument("--num-items", type=int, default=100_000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run(
        shard_dir=args.shard_dir,
        out_path=args.out,
        num_users=args.num_users,
        num_items=args.num_items,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
    )


if __name__ == "__main__":
    main()
