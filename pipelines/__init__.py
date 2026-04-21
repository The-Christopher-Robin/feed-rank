"""Streaming pipelines for feed-rank.

Two event sinks feed the rest of the system:

* ``profile_builder`` aggregates interaction events per user, writes a compact
  profile blob to Redis for the Go serving layer, and maintains a per-user
  candidate pool list.
* ``training_examples`` turns the same event stream into labeled training
  rows (Parquet shards) for the PyTorch training loop.

Both can run as lightweight Kafka consumers for local demos or be submitted
to a Flink cluster; see ``profile_builder.flink_job``.
"""

__all__ = [
    "events",
    "profile_builder",
    "training_examples",
    "event_producer",
]
