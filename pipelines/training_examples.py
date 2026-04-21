"""Convert the interaction stream into labeled (user, item, label) training
rows, batched into Parquet shards for the PyTorch data loader.

Each impression becomes one row; the label is the INTERACTION_WEIGHTS value
for that action. We emit rolling 5-minute shards so online training can pick
them up as soon as they close.
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .events import INTERACTION_TOPIC, Interaction, iter_json_lines

log = logging.getLogger("training_examples")

SHARD_SECONDS = 300


@dataclass(slots=True)
class Row:
    user_id: str
    video_id: str
    category: str
    action: str
    label: float
    ts_ms: int


def batch_to_parquet(rows: list[Row], out_dir: str, shard_id: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    table = pa.table({
        "user_id":  pa.array([r.user_id for r in rows]),
        "video_id": pa.array([r.video_id for r in rows]),
        "category": pa.array([r.category for r in rows]),
        "action":   pa.array([r.action for r in rows]),
        "label":    pa.array([r.label for r in rows], type=pa.float32()),
        "ts_ms":    pa.array([r.ts_ms for r in rows], type=pa.int64()),
    })
    path = os.path.join(out_dir, f"examples-{shard_id}.parquet")
    pq.write_table(table, path, compression="zstd")
    return path


def stream_to_rows(events: Iterable[Interaction]) -> Iterable[Row]:
    for ev in events:
        yield Row(
            user_id=ev.user_id,
            video_id=ev.video_id,
            category=ev.category,
            action=ev.action,
            label=float(ev.label),
            ts_ms=ev.ts_ms,
        )


def run_consumer(brokers: str, out_dir: str, shard_seconds: int = SHARD_SECONDS) -> None:
    from confluent_kafka import Consumer

    consumer = Consumer({
        "bootstrap.servers": brokers,
        "group.id": "feedrank-training-examples",
        "auto.offset.reset": "latest",
        "enable.auto.commit": True,
    })
    consumer.subscribe([INTERACTION_TOPIC])

    buf: list[Row] = []
    shard_start = int(time.time())

    try:
        while True:
            msg = consumer.poll(1.0)
            now = int(time.time())
            if msg is not None and not msg.error():
                for ev in iter_json_lines([msg.value()]):
                    buf.append(next(stream_to_rows([ev])))

            if now - shard_start >= shard_seconds and buf:
                shard_id = time.strftime("%Y%m%dT%H%M%S", time.gmtime(shard_start))
                path = batch_to_parquet(buf, out_dir, shard_id)
                log.info("wrote %d rows to %s", len(buf), path)
                buf.clear()
                shard_start = now
    except KeyboardInterrupt:
        if buf:
            shard_id = time.strftime("%Y%m%dT%H%M%S", time.gmtime(shard_start))
            batch_to_parquet(buf, out_dir, shard_id)
    finally:
        consumer.close()


def sample_label_distribution(rows: list[Row]) -> dict[str, float]:
    """Used by the training-examples test and by the training loop's sanity
    check to make sure we don't ship a shard of all-negative or all-positive
    labels into the online learner."""
    if not rows:
        return {}
    labels = np.array([r.label for r in rows], dtype=np.float32)
    pos = float((labels > 0).mean())
    neg = float((labels < 0).mean())
    zero = float((labels == 0).mean())
    return {"positive": pos, "negative": neg, "zero": zero, "mean": float(labels.mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brokers", default="localhost:29092")
    ap.add_argument("--out-dir", default="../data/examples")
    ap.add_argument("--shard-seconds", type=int, default=SHARD_SECONDS)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_consumer(args.brokers, args.out_dir, args.shard_seconds)


if __name__ == "__main__":
    main()
