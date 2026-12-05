"""Erase network: gradient reversal, DANN schedule, neutral start, probes, arm end
to end."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

import eegproj.data
import eegproj.train
from eegproj.models import build_model
from eegproj.models.erase import dann_lambda

KW = {"n_chans": 26, "n_times": 750, "sfreq": 250.0}


def test_dann_schedule():
    assert dann_lambda(0.0, 1.0) == 0.0
    assert abs(dann_lambda(1.0, 1.0) - 0.99991) < 1e-4
    assert abs(dann_lambda(0.3, 1.0) - (2 / (1 + np.exp(-3)) - 1)) < 1e-12
    xs = [dann_lambda(p, 1.0) for p in np.linspace(0, 1, 11)]
    assert all(b > a for a, b in zip(xs, xs[1:])) and dann_lambda(0.5, 0.0) == 0.0


def _model(lam, seed=0):
    torch.manual_seed(seed)
    m = build_model("erase", **KW, n_subjects=3, lambda_max=lam, total_epochs=10, batches_per_epoch=4)
    m.set_training_subjects([4, 7, 9])
    return m


def test_eval_forward_is_eegnet_with_the_same_initial_weights():
    torch.manual_seed(2)
    ref = build_model("eegnet", **KW).eval()
    torch.manual_seed(2)
    m = build_model("erase", **KW, n_subjects=40).eval()
    x = torch.randn(5, 26, 750)
    assert torch.allclose(ref(x), m({"x": x, "subject": torch.zeros(5, dtype=torch.long)}), atol=1e-6)
    assert m.subject_head.in_features == 176


def _grads(m, batch):
    m.zero_grad()
    m.train()
    for mod in m.modules():                     # dropout off so that two passes are identical
        if isinstance(mod, torch.nn.Dropout):
            mod.eval()
    m(batch)
    m.aux_loss(batch).backward()
    return m.backbone.conv_temporal.weight.grad, m.subject_head.weight.grad.clone()


def test_reversal_flips_and_scales_the_subject_gradient_and_R_blocks_it():
    x = torch.randn(6, 26, 750)
    batch = {"x": x, "subject": torch.tensor([4, 7, 9, 4, 7, 9]), "y": torch.zeros(6, dtype=torch.long)}
    p = _model(1.0)
    p.start_epoch(5)                                            # p = 0.5 -> lambda = 2 / (1 + e^-5) - 1
    lam = dann_lambda(0.5, 1.0)
    g_rev, h_rev = _grads(p, batch)
    plain = _model(1.0)                                         # same weights: the subject loss without reversal
    plain.train()
    for mod in plain.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.eval()
    plain.zero_grad()
    f = plain.backbone._features(x).flatten(1)
    F.cross_entropy(plain.subject_head(f), torch.tensor([0, 1, 2, 0, 1, 2])).backward()
    assert torch.allclose(g_rev, -lam * plain.backbone.conv_temporal.weight.grad, atol=1e-6)
    assert torch.allclose(h_rev, plain.subject_head.weight.grad, atol=1e-6)         # the head learns normally
    r = _model(0.0)
    r.start_epoch(5)
    g_r, h_r = _grads(r, batch)
    assert g_r is None and h_r.abs().sum() > 0                  # R: head trained, nothing reaches the backbone
    with pytest.raises(ValueError):
        p.train()
        p({"x": x[:1], "subject": torch.tensor([5])})           # not a training person


def test_subject_log_and_lambda_progress():
    m = _model(1.0)
    m.train()
    batch = {"x": torch.randn(4, 26, 750), "subject": torch.tensor([4, 7, 9, 4])}
    for epoch in range(2):
        m.start_epoch(epoch)
        for _ in range(4):
            m(batch)
    m.start_epoch(-1)
    assert [r["epoch"] for r in m.subject_log] == [0, 1]
    assert m.subject_log[0]["lambda"] < m.subject_log[1]["lambda"] < dann_lambda(0.2, 1.0) + 1e-9


def test_probe_features_hook_matches_and_probe_separates():
    from scripts.erase import fit_probe, network_features
    torch.manual_seed(3)
    ref = build_model("eegnet", **KW)
    torch.manual_seed(3)
    m = build_model("erase", **KW, n_subjects=40)
    X = np.random.default_rng(0).standard_normal((10, 26, 750)).astype(np.float32)
    a, b = network_features(ref, X, "cpu"), network_features(m, X, "cpu")
    assert a.shape == (10, 176) and np.allclose(a, b, atol=1e-5)
    rng = np.random.default_rng(1)
    who = np.repeat(np.arange(4), 50)
    feats = rng.standard_normal((200, 10)) + 3 * np.eye(10)[who]
    assert fit_probe(feats[::2], who[::2], feats[1::2], who[1::2]) > 0.9


def _fake_subject(s, cfg=None, cache_dir=None):
    rng = np.random.default_rng(s)
    return {sess: {"X": rng.standard_normal((26, 26, 750)).astype(np.float32) * (1 + s / 10),
                   "y": np.array([0, 1] * 13, np.int64), "rest": rng.standard_normal((26, 3000)).astype(np.float32)}
            for sess in ("1", "2")}


@pytest.fixture
def tiny(monkeypatch):
    class Short(eegproj.train.TrainConfig):
        def __init__(self, **kw):
            super().__init__(**{"epochs": 2, "patience": 1, "batch_size": 16, **kw})
    monkeypatch.setattr(eegproj.data, "load_subject", _fake_subject)
    monkeypatch.setattr(eegproj.train, "TrainConfig", Short)
    monkeypatch.setattr(eegproj.train, "get_device", lambda: torch.device("cpu"))


@pytest.mark.parametrize("arm", ["erase_p", "erase_r"])
def test_erase_arm_runs_end_to_end(tiny, tmp_path, arm):
    from eegproj.checkpoint import load_checkpoint
    from scripts.erase import train_erase
    out = tmp_path / arm
    train_erase(arm, "dev0", 0, 5.0, out)
    res = json.loads((out / "result.json").read_text())
    assert res["epochs_run"] == 2 and res["lambda_max"] == (1.0 if arm == "erase_p" else 0.0)
    assert res["subject_head_at_best_epoch"] is not None
    ps = pd.read_csv(out / "per_subject.csv")
    assert len(ps) == 9 and (ps.n_trials == 6).all()
    log = json.loads((out / "subject_log.json").read_text())
    assert len(log) == 2 and (log[1]["lambda"] > 0) == (arm == "erase_p")
    model, scaler, meta = load_checkpoint(out / "ckpt.pt")
    assert meta["model"] == "erase" and meta["scored_trials"] == "21-200"
