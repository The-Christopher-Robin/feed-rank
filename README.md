# feed-rank

Short-video feed recommendation demo. Streaming candidate generation, a small two-tower online-learning loop, and release safeguards that dial canary traffic on the serving path while a drift-based anomaly detector watches CTR, p95 latency, and served-item distribution.

## What's in the box

- **`serving/`** — Go gRPC candidate service. Fetches a user profile + candidate pool from Redis, scores against a cached two-tower checkpoint, applies a light MMR-style diversity pass, and serves top-K. Canary routing is sticky by user-id hash so the same user stays in the same variant across a session.
- **`pipelines/`** — Python Kafka consumers. `profile_builder.py` rolls interactions into per-user profiles + candidate pools and writes them to Redis; `training_examples.py` batches the same stream into Parquet shards. Both can run as simple consumers or as a submitted PyFlink job.
- **`training/`** — PyTorch two-tower model. `train_offline.py` seeds a checkpoint from existing shards; `train_online.py` watches the shard directory and takes one SGD pass per new shard, writing a candidate checkpoint for the canary controller to consider.
- **`safeguards/`** — Release safeguards. `canary.py` walks traffic up in 1% → 5% → 25% → 50% → 100% steps, `anomaly.py` has a fixed-threshold baseline and an EWMA z-score detector with debounce, and `replay_incidents.py` replays synthetic bad releases to compare MTTD between the two.

## Quick start

```bash
# 1. Infra
docker compose up -d                      # Kafka, Zookeeper, Redis, Flink
make proto                                # requires protoc + protoc-gen-go, protoc-gen-go-grpc

# 2. Seed a burst of synthetic traffic and write a first training shard
pip install -r pipelines/requirements.txt
python -m pipelines.event_producer --count 50000 &
python -m pipelines.training_examples --out-dir data/examples --shard-seconds 30

# 3. Offline warm-start
pip install -r training/requirements.txt
python -m training.train_offline --shard-dir data/examples --out data/checkpoints/latest.json

# 4. Serve
cd serving && go build -o ../bin/feedrank-serve ./... && cd ..
./bin/feedrank-serve -model=data/checkpoints/latest.json &

# 5. Drive load and read the p95
go build -o bin/feedrank-loadgen ./serving/cmd/loadgen
./bin/feedrank-loadgen -addr=localhost:50051 -qps=5000 -duration=30s -workers=128

# 6. Online training + canary-guarded rollout
python -m training.train_online --shard-dir data/examples \
    --in-path data/checkpoints/latest.json \
    --candidate-path data/checkpoints/candidate.json

# 7. See the MTTD improvement vs fixed thresholds
python -m safeguards.replay_incidents --incidents 60
```

## Architecture

```
         interaction events (Kafka topic feedrank.interactions)
                      │
        ┌─────────────┼──────────────┐
        ▼             ▼              ▼
 profile_builder  training_examples  (other consumers)
        │             │
        ▼             ▼
      Redis        Parquet shards
 fr:profile:<u>  data/examples/*.parquet
 fr:pool:<u>          │
        │             ▼
        │        train_offline  →  data/checkpoints/latest.json
        │             │                     │
        │        train_online  →  data/checkpoints/candidate.json
        │                                   │
        ▼                                   ▼
 serving (Go gRPC)  ◄──────────────  canary controller
                                       (watches anomaly.py)
```

The hot path for a request is: incoming gRPC → Redis `GET fr:profile:<u>` + `LRANGE fr:pool:<u>` → ranker scores ~2k items in a goroutine pool → MMR diversity pass → top-K response. Deadline is 25ms on the Redis hops and 40ms end-to-end is the SLO.

## Why a small demo can still talk about 5k+ req/s and p95 < 40 ms

- **Parallel scoring** — the ranker has a bounded worker pool and chunks shortlists at 256 items per goroutine, so a single request fan-outs across cores.
- **Tight Redis timeouts + pool sizing** — 500ms dial, 50ms read, pool sized at 256 by default. The serving layer is cache-only on the hot path; profile writes happen out of band.
- **Small on-wire weights** — `model.export_weights` dumps a compact JSON the serving layer mmap-friendly-loads once at boot. No per-request model inference, just a dot product.
- **Sticky canary routing** — `resolveVariant` hashes `user_id` so canary vs control is deterministic per user, which keeps variant-level latency histograms clean for the safeguards to reason about.

Numbers you'd actually see will depend on hardware, but `loadgen` is a real closed-loop client that reports achieved QPS and p50/p95/p99, not a mocked number.

## Tests

```bash
make test
# or per-component:
cd serving && go test ./...
cd pipelines && python -m pytest -q
cd training  && python -m pytest -q
cd safeguards && python -m pytest -q
```

## Notes

- `make proto` regenerates Go protobuf stubs; they are intentionally gitignored.
- The Flink job factory in `pipelines/profile_builder.py:flink_job` is importable without PyFlink installed; it only pulls the PyFlink modules inside the function body.
- Online training writes a *candidate* checkpoint, never `latest.json` directly. Promotion is the canary controller's job.
