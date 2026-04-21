import os
import pyarrow.parquet as pq

from pipelines.events import Interaction
from pipelines.training_examples import (
    Row,
    batch_to_parquet,
    sample_label_distribution,
    stream_to_rows,
)


def test_stream_to_rows_maps_label():
    events = [
        Interaction("u1", "v1", "music", "like", 1, "s"),
        Interaction("u2", "v2", "music", "skip", 2, "s"),
    ]
    rows = list(stream_to_rows(events))
    assert rows[0].label == 1.0
    assert rows[1].label < 0


def test_batch_to_parquet_round_trip(tmp_path):
    rows = [
        Row("u1", "v1", "music", "like", 1.0, 1),
        Row("u2", "v2", "music", "skip", -0.2, 2),
    ]
    path = batch_to_parquet(rows, str(tmp_path), shard_id="test")
    assert os.path.exists(path)
    table = pq.read_table(path)
    assert table.num_rows == 2
    assert set(table.column_names) == {"user_id", "video_id", "category", "action", "label", "ts_ms"}


def test_sample_label_distribution_guards_against_degenerate_shards():
    all_skip = [Row("u", "v", "music", "skip", -0.2, 1) for _ in range(10)]
    dist = sample_label_distribution(all_skip)
    assert dist["positive"] == 0.0
    assert dist["negative"] == 1.0
