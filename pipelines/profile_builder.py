"""User profile + candidate-pool builder.

Consumes interaction events, maintains a rolling per-user state, and every
flush writes two things to Redis:

* ``fr:profile:<user>``  -- JSON blob with a 64-dim average watched-item
  embedding, the last N recent items, and the user's top categories.
* ``fr:pool:<user>``     -- Redis list of ~1-2k candidate video_ids the
  serving ranker can use as its shortlist. Built from co-watched items in
  this user's active session plus category-trending items.

The simple consumer runs as one Python process for demos. The ``flink_job``
factory at the bottom wraps the same logic for a PyFlink DataStream job so
the job can be submitted to the Flink cluster in docker-compose.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .events import INTERACTION_TOPIC, Interaction, iter_json_lines

log = logging.getLogger("profile_builder")

EMB_DIM = 64
RECENT_ITEMS = 40
PROFILE_TTL_S = 7 * 24 * 3600
POOL_SIZE = 1500


@dataclass
class _UserState:
    emb_sum: np.ndarray = field(default_factory=lambda: np.zeros(EMB_DIM, dtype=np.float32))
    emb_count: int = 0
    recent: deque[str] = field(default_factory=lambda: deque(maxlen=RECENT_ITEMS))
    cat_counts: Counter[str] = field(default_factory=Counter)
    co_watched: Counter[str] = field(default_factory=Counter)
    last_update_ms: int = 0


class ProfileBuilder:
    """In-memory aggregator. Production would back this with RocksDB state,
    but Redis as the final sink is enough for the demo."""

    def __init__(self, item_emb: dict[str, np.ndarray], trending_by_cat: dict[str, list[str]]):
        self.item_emb = item_emb
        self.trending = trending_by_cat
        self._users: dict[str, _UserState] = defaultdict(_UserState)

    def ingest(self, ev: Interaction) -> None:
        s = self._users[ev.user_id]
        s.last_update_ms = ev.ts_ms
        if ev.action in ("watch_75", "finish", "like", "share"):
            s.recent.append(ev.video_id)
            s.cat_counts[ev.category] += 1
            emb = self.item_emb.get(ev.video_id)
            if emb is not None:
                s.emb_sum += emb
                s.emb_count += 1
            for v in list(s.recent)[-8:]:
                if v != ev.video_id:
                    s.co_watched[v] += 1

    def snapshot(self, user_id: str) -> tuple[dict, list[str]] | None:
        s = self._users.get(user_id)
        if s is None or s.emb_count == 0:
            return None
        emb = (s.emb_sum / max(s.emb_count, 1)).astype(np.float32)
        top_cats = [c for c, _ in s.cat_counts.most_common(3)]
        profile = {
            "user_id": user_id,
            "embedding": emb.tolist(),
            "recent_items": list(s.recent),
            "watched_cats": top_cats,
            "updated_at": int(s.last_update_ms / 1000),
        }
        pool = self._build_pool(user_id, top_cats)
        return profile, pool

    def _build_pool(self, user_id: str, top_cats: list[str]) -> list[str]:
        s = self._users[user_id]
        pool: list[str] = []
        seen: set[str] = set()
        for vid, _ in s.co_watched.most_common(POOL_SIZE // 3):
            if vid not in seen:
                pool.append(vid); seen.add(vid)
        for cat in top_cats:
            for vid in self.trending.get(cat, []):
                if vid not in seen:
                    pool.append(vid); seen.add(vid)
                if len(pool) >= POOL_SIZE:
                    break
        return pool[:POOL_SIZE]


def run_consumer(
    brokers: str,
    redis_url: str,
    item_emb_path: str,
    trending_path: str,
    flush_every: int = 200,
) -> None:
    # Imports are lazy so unit tests don't need Kafka/Redis installed.
    from confluent_kafka import Consumer
    import redis

    item_emb = _load_item_emb(item_emb_path)
    trending = _load_trending(trending_path)
    builder = ProfileBuilder(item_emb=item_emb, trending_by_cat=trending)

    consumer = Consumer({
        "bootstrap.servers": brokers,
        "group.id": "feedrank-profile-builder",
        "auto.offset.reset": "latest",
        "enable.auto.commit": True,
    })
    consumer.subscribe([INTERACTION_TOPIC])
    r = redis.Redis.from_url(redis_url)

    n_since_flush = 0
    dirty: set[str] = set()
    try:
        while True:
            msg = consumer.poll(0.5)
            if msg is None:
                _flush(builder, r, dirty)
                dirty.clear()
                n_since_flush = 0
                continue
            if msg.error():
                log.warning("consumer error: %s", msg.error())
                continue
            for ev in iter_json_lines([msg.value()]):
                builder.ingest(ev)
                dirty.add(ev.user_id)
                n_since_flush += 1
            if n_since_flush >= flush_every:
                _flush(builder, r, dirty)
                dirty.clear()
                n_since_flush = 0
    except KeyboardInterrupt:
        _flush(builder, r, dirty)
    finally:
        consumer.close()


def _flush(builder: ProfileBuilder, r, users: Iterable[str]) -> None:
    pipe = r.pipeline()
    for u in users:
        snap = builder.snapshot(u)
        if snap is None:
            continue
        profile, pool = snap
        pipe.set(f"fr:profile:{u}", json.dumps(profile), ex=PROFILE_TTL_S)
        if pool:
            pipe.delete(f"fr:pool:{u}")
            pipe.rpush(f"fr:pool:{u}", *pool)
            pipe.expire(f"fr:pool:{u}", PROFILE_TTL_S)
    pipe.execute()


def _load_item_emb(path: str) -> dict[str, np.ndarray]:
    try:
        with open(path) as f:
            raw = json.load(f)
        return {k: np.array(v, dtype=np.float32) for k, v in raw["item_emb"].items()}
    except FileNotFoundError:
        log.warning("no item embeddings at %s; running with empty dict", path)
        return {}


def _load_trending(path: str) -> dict[str, list[str]]:
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def flink_job(item_emb_path: str, trending_path: str, brokers: str, redis_url: str):
    """Build a PyFlink DataStream job that wraps ``ProfileBuilder``.

    Kept as a factory so the test suite (which doesn't need PyFlink installed)
    can import this module cheaply. Call ``flink_job(...).execute()`` from a
    Flink submit script.
    """
    from pyflink.datastream import StreamExecutionEnvironment
    from pyflink.datastream.connectors.kafka import KafkaSource, KafkaOffsetsInitializer
    from pyflink.common.serialization import SimpleStringSchema
    from pyflink.common.watermark_strategy import WatermarkStrategy

    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(2)

    source = (
        KafkaSource.builder()
        .set_bootstrap_servers(brokers)
        .set_topics(INTERACTION_TOPIC)
        .set_group_id("feedrank-profile-builder-flink")
        .set_starting_offsets(KafkaOffsetsInitializer.latest())
        .set_value_only_deserializer(SimpleStringSchema())
        .build()
    )

    item_emb = _load_item_emb(item_emb_path)
    trending = _load_trending(trending_path)

    def _process(raw):
        builder = ProfileBuilder(item_emb=item_emb, trending_by_cat=trending)
        for ev in iter_json_lines([raw]):
            builder.ingest(ev)
            snap = builder.snapshot(ev.user_id)
            if snap is not None:
                profile, pool = snap
                yield (ev.user_id, json.dumps(profile), pool)

    ds = env.from_source(source, WatermarkStrategy.no_watermarks(), "interactions")
    ds.flat_map(_process).name("profile-builder")
    return env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brokers", default="localhost:29092")
    ap.add_argument("--redis", default="redis://localhost:6379/0")
    ap.add_argument("--item-emb", default="../data/checkpoints/latest.json")
    ap.add_argument("--trending", default="../data/trending.json")
    ap.add_argument("--flush-every", type=int, default=200)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_consumer(
        brokers=args.brokers,
        redis_url=args.redis,
        item_emb_path=args.item_emb,
        trending_path=args.trending,
        flush_every=args.flush_every,
    )


if __name__ == "__main__":
    main()
