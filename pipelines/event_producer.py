"""Seed Kafka with synthetic interaction events.

Runs either in "burst" mode (one-shot for tests) or "steady" mode (continuous
trickle for demos). Not production code, but the output schema is what the
real client would emit.
"""
from __future__ import annotations

import argparse
import random
import time
from typing import Iterator

from .events import INTERACTION_TOPIC, Interaction, INTERACTION_WEIGHTS

CATEGORIES = ["sports", "cooking", "music", "gaming", "comedy", "news", "diy", "travel"]
ACTIONS = list(INTERACTION_WEIGHTS.keys())


def _biased_action(rng: random.Random) -> str:
    # Most real traffic is impressions; like/share are rare.
    r = rng.random()
    if r < 0.55:
        return "impression"
    if r < 0.70:
        return "skip"
    if r < 0.82:
        return "watch_25"
    if r < 0.92:
        return "watch_75"
    if r < 0.97:
        return "finish"
    if r < 0.99:
        return "like"
    return "share"


def synthetic_stream(
    n_users: int,
    n_videos: int,
    seed: int = 7,
    rate_per_sec: float | None = None,
) -> Iterator[Interaction]:
    rng = random.Random(seed)
    user_ids = [f"u{i}" for i in range(n_users)]
    video_ids = [f"v{i:06d}" for i in range(n_videos)]
    video_cats = {v: CATEGORIES[hash(v) % len(CATEGORIES)] for v in video_ids}

    interval = 1.0 / rate_per_sec if rate_per_sec else 0.0
    while True:
        uid = rng.choice(user_ids)
        vid = rng.choice(video_ids)
        yield Interaction(
            user_id=uid,
            video_id=vid,
            category=video_cats[vid],
            action=_biased_action(rng),
            ts_ms=int(time.time() * 1000),
            session_id=f"s{rng.randint(0, 999_999)}",
        )
        if interval:
            time.sleep(interval)


def _produce_kafka(brokers: str, events: Iterator[Interaction], limit: int | None) -> int:
    from confluent_kafka import Producer  # imported lazily so tests don't need it

    producer = Producer({"bootstrap.servers": brokers, "linger.ms": 20, "compression.type": "lz4"})
    sent = 0
    for ev in events:
        producer.produce(INTERACTION_TOPIC, key=ev.user_id.encode(), value=ev.to_json().encode())
        sent += 1
        if sent % 5000 == 0:
            producer.poll(0)
        if limit and sent >= limit:
            break
    producer.flush(10)
    return sent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--brokers", default="localhost:29092")
    ap.add_argument("--users", type=int, default=50_000)
    ap.add_argument("--videos", type=int, default=100_000)
    ap.add_argument("--count", type=int, default=100_000, help="0 = run forever")
    ap.add_argument("--rate", type=float, default=0.0, help="events/sec throttle (0 = max)")
    args = ap.parse_args()

    stream = synthetic_stream(
        n_users=args.users,
        n_videos=args.videos,
        rate_per_sec=args.rate if args.rate > 0 else None,
    )
    limit = args.count if args.count > 0 else None
    sent = _produce_kafka(args.brokers, stream, limit)
    print(f"produced {sent} events to {INTERACTION_TOPIC}")


if __name__ == "__main__":
    main()
