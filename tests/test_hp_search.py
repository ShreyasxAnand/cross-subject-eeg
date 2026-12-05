"""Hyperparameter search plumbing: the overrides reach the optimiser and the backbone, the default is
unchanged, the extra logging draws no random number, the selection metric."""
import numpy as np
import pytest
import torch

from eegproj.models import build_model
from eegproj.train import TrainConfig, TrialDataset, fit, split_hp
from scripts.hp_search import jobs_of, smooth_peak

KW = {"n_chans": 26, "n_times": 750, "sfreq": 250.0}


def test_split_hp_separates_training_and_backbone_fields_and_refuses_unknown_names():
    tr, bb = split_hp({"lr": 3e-3, "batch_size": 32, "drop_prob": 0.5, "F1": 16})
    assert tr == {"lr": 3e-3, "batch_size": 32} and bb == {"drop_prob": 0.5, "F1": 16}
    assert split_hp(None) == ({}, {}) and split_hp({}) == ({}, {})
    assert TrainConfig(seed=1, **tr).lr == 3e-3
    with pytest.raises(ValueError):
        split_hp({"learning_rate": 1e-3})


@pytest.mark.parametrize("name,extra", [("twin", {}), ("adapt3", {"conditioning": False}), ("adapt3", {})])
def test_backbone_overrides_reach_the_model_and_none_leaves_it_as_it_was(name, extra):
    torch.manual_seed(0)
    a = build_model(name, **KW, **extra)
    torch.manual_seed(0)
    b = build_model(name, **KW, **extra, **split_hp({})[1])
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))
    torch.manual_seed(0)
    c = build_model(name, **KW, **extra, drop_prob=0.5, F1=16)
    assert c.backbone.drop_1.p == 0.5 and c.backbone.drop_2.p == 0.5 and a.backbone.drop_1.p == 0.25
    assert c.backbone.conv_temporal.out_channels == 16 and c.backbone.conv_spatial.out_channels == 32
    x = torch.randn(4, 26, 750)
    c.eval()
    with torch.no_grad():
        if name == "twin":
            lo, lo_m = c(x), c(x[:, c.mirror])
            assert torch.allclose(lo, -lo_m, atol=1e-5)                 # still exactly odd at another width
        elif not extra:
            c.neutral = True
            assert c({"x": x}).shape == (4, 2)
        else:
            assert c({"x": x}).shape == (4, 2)


def _data(n=96, seed=0):
    g = np.random.default_rng(seed)
    X = g.standard_normal((n, 26, 750)).astype(np.float32)
    y = g.integers(0, 2, n)
    return TrialDataset(X, y, np.zeros(n, dtype=np.int64))


def test_loss_logging_changes_no_weight_and_no_random_number():
    hist, weights = [], []
    for stride in (0, 4):
        torch.manual_seed(3)
        m = build_model("twin", **KW)
        m, info = fit(m, _data(), _data(48, 1), TrainConfig(epochs=3, batch_size=16, seed=3, train_eval_stride=stride),
                      device=torch.device("cpu"), log_every=0)
        hist.append(info["history"])
        weights.append([p.clone() for p in m.state_dict().values()])
    assert all(torch.equal(p, q) for p, q in zip(*weights))
    for a, b in zip(*hist):
        assert a["train_loss"] == b["train_loss"] and a["val_acc"] == b["val_acc"] and a["val_loss"] == b["val_loss"]
        assert "train_eval_loss" not in a and np.isfinite(b["train_eval_loss"]) and 0 <= b["train_eval_acc"] <= 1


def test_learning_rate_and_weight_decay_reach_the_optimiser(monkeypatch):
    seen = {}
    real = torch.optim.AdamW

    def spy(params, **kw):
        seen.update(kw)
        return real(params, **kw)

    monkeypatch.setattr(torch.optim, "AdamW", spy)
    torch.manual_seed(0)
    fit(build_model("twin", **KW), _data(32), _data(32, 1),
        TrainConfig(epochs=1, batch_size=16, **split_hp({"lr": 3e-3, "weight_decay": 0.1})[0]),
        device=torch.device("cpu"), log_every=0)
    assert seen == {"lr": 3e-3, "weight_decay": 0.1}


def test_selection_metric_is_the_peak_of_the_moving_average():
    v = [0.5, 0.9, 0.5, 0.5, 0.5, 0.7, 0.7, 0.7, 0.7, 0.7]
    assert smooth_peak(v, 5) == pytest.approx(0.7)             # one lucky epoch does not win
    assert smooth_peak([0.6, 0.8], 5) == pytest.approx(0.7)


def test_jobs_cover_every_configuration_arm_fold_and_seed_once():
    cfgs = [{"tag": "base", "arms": ["v3_off", "twin"], "hp": {}}, {"tag": "lr", "arms": ["twin"], "hp": {"lr": 1}}]
    jobs = jobs_of(cfgs, ["dev0", "dev2"], [0, 1])
    assert len(jobs) == 12 and len({j[:4] for j in jobs}) == 12
    assert jobs[0][:4] == ("base", "v3_off", "dev0", 0) and jobs[-1][:4] == ("lr", "twin", "dev2", 1)
