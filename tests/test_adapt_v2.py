"""Adapt v2: reference features, centred conditioning, mixing, arms end to end."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

import eegproj.data
import eegproj.train
from eegproj.align import align, ea_matrix, reference_matrix, split_reference
from eegproj.checkpoint import load_checkpoint
from eegproj.models import build_model
from eegproj.models.adapt2 import RefTable, count_parameters_v2, polar_rotation
from eegproj.ref_features import RefStandardiser, band_cross_spectra, log_power
from eegproj.rest_features import full_features
from scripts.run_jobs import train_one_v2

KW = {"n_chans": 26, "n_times": 750, "sfreq": 250.0}
RNG = np.random.default_rng(0)


def test_cross_spectra_diagonal_is_v1_welch_power_and_rotation_is_exact():
    x = RNG.standard_normal((26, 15000)).astype(np.float32)
    x[2] += 4 * np.sin(2 * np.pi * 10.25 * np.arange(15000) / 250)
    S = band_cross_spectra(x, 250.0)
    assert S.shape == (13, 26, 26) and np.allclose(S, S.transpose(0, 2, 1), atol=1e-6)
    assert np.allclose(log_power(S), full_features(x, 250.0), atol=1e-4)          # same as v1's rest features
    Q = polar_rotation(np.eye(26) + 0.1 * RNG.standard_normal((26, 26)))
    assert np.allclose(Q @ Q.T, np.eye(26), atol=1e-10)
    rotated = band_cross_spectra((Q @ x.astype(np.float64)).astype(np.float32), 250.0)
    assert np.allclose(log_power(S, Q), log_power(rotated), atol=1e-3)
    trials = RNG.standard_normal((20, 26, 750)).astype(np.float32)                 # trials: 2 segments each
    assert band_cross_spectra(trials, 250.0).shape == (13, 26, 26)


def test_reference_split_and_alignment():
    X = RNG.standard_normal((200, 4, 100)).astype(np.float32)
    ref, use = split_reference(X)
    assert ref.shape[0] == 20 and use.shape[0] == 180 and np.array_equal(ref, X[:20])
    Z = align(ref, reference_matrix(ref))
    R = np.einsum("nct,ndt->cd", Z.astype(np.float64), Z) / (20 * 100)
    assert np.allclose(R, np.eye(4), atol=1e-4)
    rest = RNG.standard_normal((4, 3000))
    assert np.allclose(reference_matrix(rest), ea_matrix(rest[None]))


def _table(train_ids=(1, 2), others=(3,), sigma=0.1, seed=0):
    S = {}
    for s in list(train_ids) + list(others):
        x = RNG.standard_normal((26, 3000)).astype(np.float32) * (1 + s / 10)
        S[s] = band_cross_spectra(x, 250.0)
    rsc = RefStandardiser().fit([log_power(S[s]) for s in train_ids])
    return S, RefTable(S, rsc.mean_, rsc.std_, train_ids=train_ids, seed=seed, sigma=sigma)


def test_centred_conditioning_is_exactly_neutral_for_the_average_reference_even_with_dropout():
    torch.manual_seed(0)
    m = build_model("adapt2", **KW)
    with torch.no_grad():
        for lin in (m.gain, m.film_temporal, m.film_spatial):
            lin.weight.normal_()
    m.train()
    g, (st, ht), (ss, hs) = m.condition(torch.zeros(8, 26, 13))
    assert torch.equal(g, torch.ones(8, 26)) and torch.equal(st, torch.ones(8, 8)) and torch.equal(ht, torch.zeros(8, 8))
    assert torch.equal(ss, torch.ones(8, 16)) and torch.equal(hs, torch.zeros(8, 16))
    g2, *_ = m.condition(torch.randn(8, 26, 13))
    assert not torch.allclose(g2, torch.ones(8, 26))


def test_neutral_start_equals_eegnet_and_training_rotates_only_training_people():
    torch.manual_seed(3)
    ref = build_model("eegnet", **KW)
    torch.manual_seed(3)
    m = build_model("adapt2", **KW)
    S, t = _table()
    m.attach_ref(t)
    x = torch.randn(6, 26, 750)
    s = torch.tensor([1, 2, 3, 1, 2, 3])
    ref.eval(); m.eval()
    assert torch.allclose(ref(x), m({"x": x, "subject": s}), atol=1e-6)            # neutral start, no rotation
    m.start_epoch(0)
    Q = t.T[s]                                   # scale None: T = Q
    assert torch.equal(t.Q[3], torch.eye(26)) and not torch.allclose(t.Q[1], torch.eye(26))
    ref.train(); m.train()                       # batch norm in training mode; dropout off in both (the encoder's
    for mod in list(ref.modules()) + list(m.modules()):                      # dropout would shift the RNG stream)
        if isinstance(mod, torch.nn.Dropout):
            mod.eval()
    a = ref(torch.bmm(Q, x))
    b = m({"x": x, "subject": s})
    assert torch.allclose(a, b, atol=1e-5)
    p = count_parameters_v2(m)
    assert p["backbone"] == 2362 and p["total"] == sum(v for k, v in p.items() if k != "total")


def test_ref_table_rotation_features_replace_restore_and_reproducibility():
    S, t = _table()
    f0 = t.feats.clone()
    t.resample()
    assert torch.equal(t.feats[3], f0[3]) and not torch.allclose(t.feats[1], f0[1])
    Q1 = t.Q[1].numpy().astype(np.float64)
    want = (log_power(S[1], Q1) - t.mean.numpy()) / t.std.numpy()
    assert np.allclose(t.feats[1].numpy(), want, atol=1e-4)
    old = t.replace([3], [1])
    assert np.allclose(t.feats[3].numpy(), (log_power(S[1]) - t.mean.numpy()) / t.std.numpy(), atol=1e-4)
    t.restore([3], old)
    assert torch.allclose(t.feats[3], f0[3])
    _, a = _table(seed=4); _, b = _table(seed=4)
    a.resample(); b.resample()
    assert torch.equal(a.Q, b.Q)
    _, z = _table(sigma=0.0)
    z.resample()
    assert torch.equal(z.Q[1], torch.eye(26))
    assert torch.isnan(t.feats[0]).all()


def _fake_subject(s, cfg=None, cache_dir=None):
    rng = np.random.default_rng(s)
    return {sess: {"X": rng.standard_normal((26, 26, 750)).astype(np.float32) * (1 + s / 10),
                   "y": np.array([0, 1] * 13, np.int64),
                   "rest": rng.standard_normal((26, 15000)).astype(np.float32) * (1 + s / 10)}
            for sess in ("1", "2")}


@pytest.fixture
def tiny(monkeypatch):
    class Short(eegproj.train.TrainConfig):
        def __init__(self, **kw):
            super().__init__(**{"epochs": 2, "patience": 1, **kw})
    monkeypatch.setattr(eegproj.data, "load_subject", _fake_subject)
    monkeypatch.setattr(eegproj.train, "TrainConfig", Short)
    monkeypatch.setattr(eegproj.train, "get_device", lambda: torch.device("cpu"))


@pytest.mark.parametrize("arm", ["ea_rest", "ea_first20", "adapt2", "adapt2_const"])
def test_v2_arm_runs_scores_only_trials_after_the_reference(tiny, tmp_path, arm):
    out = tmp_path / arm
    train_one_v2(arm, "dev0", 0, 5.0, out)
    res = json.loads((out / "result.json").read_text())
    assert res["epochs_run"] == 2 and res["ref"] == ("rest" if arm == "ea_rest" else "first20")
    ps = pd.read_csv(out / "per_subject.csv")
    assert len(ps) == 9 and (ps.n_trials == 6).all()                      # 26 trials - 20 reference
    model, scaler, meta = load_checkpoint(out / "ckpt.pt")
    assert meta["scored_trials"] == "21-200"
    if arm.startswith("adapt2"):
        assert meta["model"] == "adapt2" and np.asarray(meta["ref_mean"]).shape == (26, 13)
        assert meta["constant_reference"] == (arm == "adapt2_const")
    assert (out / "per_subject_swapped.csv").exists() == (arm == "adapt2")
    if arm == "adapt2":
        sw = pd.read_csv(out / "per_subject_swapped.csv")
        assert (sw.subject != sw.donor).all() and sorted(sw.donor) == sorted(sw.subject)


def test_mixing_under_the_scaler_equals_mix_then_realign():
    """Mixing the aligned trial and reference by M and re-aligning from the mixed reference, then scaling, gives
    exactly what the table does with T = D^-1 Q D (Q = polar(M)) on scaled data, for trials and features."""
    rng = np.random.default_rng(7)
    raw_ref = rng.standard_normal((20, 26, 750)) * rng.uniform(0.5, 3, 26)[None, :, None]
    W = reference_matrix(raw_ref)
    aligned_ref = align(raw_ref, W).astype(np.float64)
    trial = align(rng.standard_normal((1, 26, 750)), W)[0].astype(np.float64)
    d = rng.uniform(0.95, 1.65, 26)                                          # ChannelScaler SDs
    S = band_cross_spectra((aligned_ref / d[None, :, None]).astype(np.float32), 250.0)
    rsc = RefStandardiser().fit([log_power(S)])
    t = RefTable({1: S, 2: S}, rsc.mean_, rsc.std_, train_ids=[1], sigma=0.1, scale=d)
    M = np.eye(26) + 0.1 * rng.standard_normal((26, 26))
    mixed_ref = np.einsum("cd,ndt->nct", M, aligned_ref)
    W2 = reference_matrix(mixed_ref)                                         # re-align from the mixed reference
    lit_ref = np.einsum("cd,ndt->nct", W2, mixed_ref) / d[None, :, None]
    lit_trial = (W2 @ (M @ trial)) / d[:, None]
    t.Q[1] = torch.as_tensor(polar_rotation(M), dtype=torch.float32)
    t._refresh(torch.tensor([1]))
    want = log_power(band_cross_spectra(lit_ref.astype(np.float32), 250.0))
    got = t.feats[1].numpy() * rsc.std_ + rsc.mean_                          # undo the (one-person) standardiser
    assert np.allclose(got, want, atol=1e-3)
    got_trial = t.T[1].numpy().astype(np.float64) @ (trial / d[:, None])
    assert np.allclose(got_trial, lit_trial, atol=2e-4 * np.abs(lit_trial).max())
    assert torch.equal(t.T[2], torch.eye(26))
