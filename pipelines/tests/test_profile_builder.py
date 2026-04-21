import numpy as np

from pipelines.events import Interaction
from pipelines.profile_builder import ProfileBuilder, EMB_DIM


def _emb(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(EMB_DIM).astype(np.float32)


def test_profile_builds_only_after_positive_engagement():
    item_emb = {"v1": _emb(1), "v2": _emb(2), "v3": _emb(3)}
    b = ProfileBuilder(item_emb=item_emb, trending_by_cat={"music": ["v3"]})

    # impression alone should NOT create a profile (no implicit positive)
    b.ingest(Interaction("u1", "v1", "music", "impression", 1, "s1"))
    assert b.snapshot("u1") is None

    # a finish should populate
    b.ingest(Interaction("u1", "v1", "music", "finish", 2, "s1"))
    snap = b.snapshot("u1")
    assert snap is not None
    profile, pool = snap
    assert profile["user_id"] == "u1"
    assert len(profile["embedding"]) == EMB_DIM
    assert "music" in profile["watched_cats"]


def test_pool_includes_trending_for_top_cats():
    item_emb = {"v1": _emb(1), "v2": _emb(2)}
    trending = {"music": ["v2", "v5", "v9"]}
    b = ProfileBuilder(item_emb=item_emb, trending_by_cat=trending)

    for _ in range(3):
        b.ingest(Interaction("u1", "v1", "music", "like", 1, "s1"))
    snap = b.snapshot("u1")
    assert snap is not None
    _, pool = snap
    assert "v5" in pool or "v9" in pool


def test_recent_items_cap():
    item_emb = {f"v{i}": _emb(i) for i in range(60)}
    b = ProfileBuilder(item_emb=item_emb, trending_by_cat={})
    for i in range(60):
        b.ingest(Interaction("u1", f"v{i}", "music", "watch_75", i, "s1"))
    profile, _ = b.snapshot("u1")
    # deque is capped at RECENT_ITEMS so snapshot stays bounded
    assert len(profile["recent_items"]) <= 40
