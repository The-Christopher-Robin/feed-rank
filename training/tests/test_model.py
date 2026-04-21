import json
import os

import torch

from training.dataset import ExamplesDataset, build_vocab
from training.model import TwoTower, TwoTowerConfig


def test_forward_shape():
    cfg = TwoTowerConfig(num_users=100, num_items=500, emb_dim=16, num_categories=9)
    net = TwoTower(cfg)
    u = torch.randint(0, 100, (8,))
    utop = torch.randint(0, 9, (8,))
    i = torch.randint(0, 500, (8,))
    ic = torch.randint(0, 9, (8,))
    s = net(u, utop, i, ic)
    assert s.shape == (8,)


def test_export_weights_is_json_loadable(tmp_path):
    cfg = TwoTowerConfig(num_users=4, num_items=6, emb_dim=8, num_categories=9)
    net = TwoTower(cfg)
    vocab = build_vocab(num_users=4, num_items=6)
    payload = net.export_weights(vocab.user_keys, vocab.item_keys, version="test-123")
    assert payload["dim"] == 8
    assert len(payload["item_emb"]) == 6

    out = tmp_path / "ck.json"
    out.write_text(json.dumps(payload))
    assert os.path.exists(out)


def test_training_step_reduces_loss_on_trivial_data():
    torch.manual_seed(0)
    cfg = TwoTowerConfig(num_users=10, num_items=10, emb_dim=16, num_categories=9)
    net = TwoTower(cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)

    u = torch.arange(10)
    utop = torch.zeros(10, dtype=torch.long)
    i = torch.arange(10)
    ic = torch.zeros(10, dtype=torch.long)
    # Target = 1.0 for all: model should be able to push scores toward 1.
    y = torch.ones(10)

    losses = []
    for _ in range(50):
        s = net(u, utop, i, ic)
        loss = torch.nn.functional.mse_loss(s, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]


def test_dataset_handles_empty_shards():
    vocab = build_vocab(num_users=10, num_items=20)
    ds = ExamplesDataset([], vocab)
    assert len(ds) == 0
