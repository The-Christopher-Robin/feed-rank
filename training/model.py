"""Two-tower model for short-video feed ranking.

Simple on purpose. The user tower eats an embedding index plus a few dense
features (recent activity, top category hash). The video tower eats an
embedding index plus category. Score is dot product + a light popularity
prior so cold items aren't stranded.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class TwoTowerConfig:
    num_users: int
    num_items: int
    num_categories: int = 32
    emb_dim: int = 64
    dropout: float = 0.1


class UserTower(nn.Module):
    def __init__(self, cfg: TwoTowerConfig):
        super().__init__()
        self.user_emb = nn.Embedding(cfg.num_users, cfg.emb_dim)
        self.cat_emb = nn.Embedding(cfg.num_categories, cfg.emb_dim)
        self.dense = nn.Sequential(
            nn.Linear(cfg.emb_dim * 2, cfg.emb_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.emb_dim, cfg.emb_dim),
        )

    def forward(self, user_ids: torch.Tensor, top_cat: torch.Tensor) -> torch.Tensor:
        u = self.user_emb(user_ids)
        c = self.cat_emb(top_cat)
        x = torch.cat([u, c], dim=-1)
        return nn.functional.normalize(self.dense(x), dim=-1)


class ItemTower(nn.Module):
    def __init__(self, cfg: TwoTowerConfig):
        super().__init__()
        self.item_emb = nn.Embedding(cfg.num_items, cfg.emb_dim)
        self.cat_emb = nn.Embedding(cfg.num_categories, cfg.emb_dim)
        self.dense = nn.Sequential(
            nn.Linear(cfg.emb_dim * 2, cfg.emb_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.emb_dim, cfg.emb_dim),
        )
        # per-item popularity prior, learned alongside embeddings
        self.pop = nn.Embedding(cfg.num_items, 1)
        nn.init.zeros_(self.pop.weight)

    def forward(self, item_ids: torch.Tensor, cat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.item_emb(item_ids)
        c = self.cat_emb(cat)
        x = torch.cat([e, c], dim=-1)
        v = nn.functional.normalize(self.dense(x), dim=-1)
        return v, self.pop(item_ids).squeeze(-1)


class TwoTower(nn.Module):
    def __init__(self, cfg: TwoTowerConfig):
        super().__init__()
        self.cfg = cfg
        self.user = UserTower(cfg)
        self.item = ItemTower(cfg)

    def forward(
        self,
        user_ids: torch.Tensor,
        user_top_cat: torch.Tensor,
        item_ids: torch.Tensor,
        item_cat: torch.Tensor,
    ) -> torch.Tensor:
        u = self.user(user_ids, user_top_cat)
        v, pop = self.item(item_ids, item_cat)
        dot = (u * v).sum(dim=-1)
        # Small popularity weight; enough to move cold items out of the tail
        # without letting them dominate personalized picks.
        return dot + 0.1 * pop

    @torch.no_grad()
    def export_weights(self, user_keys: list[str], item_keys: list[str], version: str) -> dict:
        """Dump serving-side weights as plain JSON. The Go serving layer loads
        this directly with json.NewDecoder."""
        dev = next(self.parameters()).device
        u_ids = torch.arange(len(user_keys), device=dev)
        i_ids = torch.arange(len(item_keys), device=dev)
        # Use a neutral top-cat for the exported user embeddings; real serving
        # recomputes the per-request user embedding from Redis profile data.
        neutral = torch.zeros_like(u_ids)
        u_vec = self.user(u_ids, neutral).cpu().numpy().tolist()
        v_vec, pop = self.item(i_ids, torch.zeros_like(i_ids))
        v_vec = v_vec.cpu().numpy().tolist()
        pop = pop.cpu().numpy().tolist()
        return {
            "version": version,
            "dim": self.cfg.emb_dim,
            "user_emb": {k: v for k, v in zip(user_keys, u_vec)},
            "item_emb": {k: v for k, v in zip(item_keys, v_vec)},
            "item_pop": {k: float(p) for k, p in zip(item_keys, pop)},
        }
