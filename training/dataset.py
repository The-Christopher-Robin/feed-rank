"""Dataset helpers for offline + online training.

Both modes share the same parquet shard format written by
``pipelines/training_examples.py``. Offline loads all shards in a dir;
online pulls only the latest unseen shards.
"""
from __future__ import annotations

import glob
import hashlib
import os
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset


CATEGORIES = [
    "sports", "cooking", "music", "gaming", "comedy",
    "news", "diy", "travel", "unknown",
]
CAT_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}


def _hash_to_id(s: str, mod: int) -> int:
    h = hashlib.blake2b(s.encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") % mod


@dataclass
class Vocab:
    num_users: int
    num_items: int
    user_keys: list[str]
    item_keys: list[str]

    def user_idx(self, u: str) -> int:
        return _hash_to_id(u, self.num_users)

    def item_idx(self, v: str) -> int:
        return _hash_to_id(v, self.num_items)


def load_shards(shard_dir: str) -> list[dict[str, np.ndarray]]:
    paths = sorted(glob.glob(os.path.join(shard_dir, "examples-*.parquet")))
    out = []
    for p in paths:
        t = pq.read_table(p)
        out.append({k: t.column(k).to_numpy(zero_copy_only=False) for k in t.column_names})
    return out


class ExamplesDataset(Dataset):
    def __init__(self, shards: Iterable[dict[str, np.ndarray]], vocab: Vocab):
        self.vocab = vocab
        if not shards:
            self.user = np.zeros(0, dtype=np.int64)
            self.item = np.zeros(0, dtype=np.int64)
            self.cat = np.zeros(0, dtype=np.int64)
            self.label = np.zeros(0, dtype=np.float32)
            return
        u, v, c, y = [], [], [], []
        for s in shards:
            u.append(np.array([vocab.user_idx(x) for x in s["user_id"]], dtype=np.int64))
            v.append(np.array([vocab.item_idx(x) for x in s["video_id"]], dtype=np.int64))
            c.append(np.array([CAT_TO_IDX.get(x, CAT_TO_IDX["unknown"]) for x in s["category"]], dtype=np.int64))
            y.append(s["label"].astype(np.float32))
        self.user = np.concatenate(u)
        self.item = np.concatenate(v)
        self.cat = np.concatenate(c)
        self.label = np.concatenate(y)

    def __len__(self) -> int:
        return len(self.user)

    def __getitem__(self, i: int):
        return (
            torch.tensor(self.user[i]),
            torch.tensor(self.cat[i]),  # user's top-cat ~ the cat of the item they engaged with; cheap proxy for demo
            torch.tensor(self.item[i]),
            torch.tensor(self.cat[i]),
            torch.tensor(self.label[i]),
        )


def build_vocab(num_users: int, num_items: int) -> Vocab:
    user_keys = [f"u{i}" for i in range(num_users)]
    item_keys = [f"v{i:06d}" for i in range(num_items)]
    return Vocab(num_users=num_users, num_items=num_items, user_keys=user_keys, item_keys=item_keys)
