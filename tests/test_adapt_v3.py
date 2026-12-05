"""Adapt v3: band split, memory bank, reader and levers, arms end to end, and the two code
hazards fixed with it."""
import math

import numpy as np
import pandas as pd
import pytest
import torch

import eegproj.data
import eegproj.train
from eegproj.align import align, euclidean_align, reference_matrix
from eegproj.bands import band_masks, band_split, whiten_bands_causal, whiten_bands_offline
from eegproj.checkpoint import load_checkpoint
from eegproj.models import build_model
from eegproj.models.adapt import RestTable
from eegproj.models.adapt3 import K_MIN, MemoryBank, count_parameters_v3
from eegproj.train import DeviceBatches, TrialDataset
from scripts.adapt_v3 import N_REF, derangement, prepare, train_v3
from scripts.eval_checks import align_each, running_matrices

KW = {"n_chans": 26, "n_times": 750, "sfreq": 250.0}
L = 26                                                    # trials per recording in these tests


# bands

def test_bands_sum_to_the_trial_and_separate_frequencies():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3, 4, 750))
    B = band_split(X, 250.0)
    assert B.shape == (5, 3, 4, 750) and np.allclose(B.sum(0), X, atol=1e-9)
    m = band_masks(1250, 250.0)
    assert m.shape == (5, 626) and np.allclose(m.sum(0), 1.0) and (m >= -1e-12).all()
    assert band_masks(1250, 250.0, edges=()).shape == (1, 626)
    t = np.arange(750) / 250.0
    for f, band in ((6.0, 0), (10.5, 1), (16.0, 2), (25.0, 3), (40.0, 4)):
        e = (band_split(np.sin(2 * np.pi * f * t)[None], 250.0) ** 2).sum(axis=(1, 2))
        assert e.argmax() == band and e[band] / e.sum() > 0.95, (f, e / e.sum())


def test_one_band_is_the_broadband_whitening_and_the_causal_one_uses_only_earlier_trials():
    rng = np.random.default_rng(1)
    X = (rng.standard_normal((30, 6, 750)) * rng.uniform(0.5, 3, 6)[None, :, None]).astype(np.float32)
    assert np.allclose(whiten_bands_offline(X, 250.0, edges=()), euclidean_align(X), atol=1e-4)
    assert np.array_equal(prepare(X, 250.0, band=False, causal=False), euclidean_align(X))
    want = np.concatenate([align(X[:N_REF], reference_matrix(X[:N_REF])),
                           align_each(X[N_REF:], running_matrices(X, start=N_REF))])
    assert np.allclose(whiten_bands_causal(X, 250.0, N_REF, edges=()), want, atol=1e-4)
    assert np.array_equal(prepare(X, 250.0, band=False, causal=True), want)
    # per band: Euclidean alignment of each band, summed
    per_band = sum(euclidean_align(b.astype(np.float32)).astype(np.float64) for b in band_split(X, 250.0))
    assert np.allclose(whiten_bands_offline(X, 250.0), per_band, atol=1e-3)
    assert np.array_equal(prepare(X, 250.0, band=True, causal=False), whiten_bands_offline(X, 250.0))
    # causal: a later trial changes nothing before it; the first 20 trials depend on the first 20 only
    Y = whiten_bands_causal(X, 250.0, N_REF)
    X2 = X.copy()
    X2[25] *= 3.0
    Y2 = whiten_bands_causal(X2, 250.0, N_REF)
    assert np.array_equal(Y[:25], Y2[:25]) and not np.allclose(Y[26:], Y2[26:])
    X3 = X.copy()
    X3[3] *= 3.0
    Y3 = whiten_bands_causal(X3, 250.0, N_REF)
    assert not np.allclose(Y[:N_REF], Y3[:N_REF]) and not np.allclose(Y[N_REF:], Y3[N_REF:])
    assert np.array_equal(prepare(X, 250.0, band=True, causal=True), Y)


# batches

def test_extra_slots_travel_with_the_trials():
    X = np.arange(10 * 2 * 3, dtype=np.float32).reshape(10, 2, 3)
    ds = TrialDataset(X, np.arange(10) % 2, np.arange(10), {"row": np.arange(100, 110)})
    g = torch.Generator().manual_seed(0)
    n = 0
    for b in DeviceBatches(ds, 4, "cpu", shuffle=True, generator=g):
        assert torch.equal(b["row"] - 100, b["subject"]) and torch.equal(b["x"][:, 0, 0], b["subject"].float() * 6)
        n += len(b["y"])
    assert n == 10 and ds[3]["row"] == 103
    plain = TrialDataset(X, np.arange(10) % 2, np.arange(10))
    assert set(plain[0]) == {"x", "y", "subject"}
    assert set(next(iter(DeviceBatches(plain, 4, "cpu")))) == {"x", "y", "subject"}
    t = TrialDataset.from_tensors(torch.from_numpy(X), torch.zeros(10, dtype=torch.long), torch.arange(10),
                                  {"row": torch.arange(10)})
    assert torch.equal(next(iter(DeviceBatches(t, 4, "cpu")))["row"], torch.arange(4))


# memory bank, reader, levers

def _bank_model(n_rec=3, seed=0, train_recs=(0, 1), heads=True):
    torch.manual_seed(seed)
    m = build_model("adapt3", **KW)
    X = torch.randn(n_rec * L, 26, 750) * (1 + torch.arange(n_rec).repeat_interleave(L)[:, None, None] / 3)
    bank = MemoryBank(X, L, train_recs=train_recs, seed=seed)
    m.attach_bank(bank)
    if heads:
        with torch.no_grad():
            m.head_film.weight.normal_(std=0.3)
            m.head_logit.weight.normal_(std=0.3)
    return m, bank


def test_training_memories_are_other_trials_of_the_same_recording():
    m, bank = _bank_model()
    rows = torch.tensor([0, 5, 25, 26, 40, 77])
    sizes = set()
    for _ in range(40):
        mem = bank.sample(rows)
        K = mem.shape[1]
        sizes.add(K)
        assert K_MIN <= K <= L - 1
        assert (mem // L == (rows // L)[:, None]).all() and (mem != rows[:, None]).all()
        assert all(len(set(r.tolist())) == K for r in mem)
    assert len(sizes) > 1
    torch.manual_seed(0)
    a = torch.rand(1)
    torch.manual_seed(0)
    bank.sample(rows)                                     # own generator: the global stream is not touched
    assert torch.equal(a, torch.rand(1))
    with pytest.raises(ValueError):
        bank.sample(torch.tensor([3 * L]))
    with pytest.raises(ValueError):
        MemoryBank(torch.zeros(27, 26, 750), L)


def test_neutral_start_is_exactly_eegnet_and_the_control_is_the_backbone():
    torch.manual_seed(3)
    ref = build_model("eegnet", **KW)
    torch.manual_seed(3)
    m = build_model("adapt3", **KW)
    torch.manual_seed(3)
    off = build_model("adapt3", conditioning=False, **KW)
    x = torch.randn(2 * L, 26, 750)
    m.attach_bank(MemoryBank(x, L, train_recs=[0]))
    batch = {"x": x[20:26], "row": torch.arange(20, 26)}
    ref.eval(), m.eval(), off.eval()
    assert torch.allclose(ref(batch["x"]), m(batch), atol=1e-6)
    assert torch.equal(off(batch), m.backbone(batch["x"])) and torch.equal(m(batch), off(batch))
    p = count_parameters_v3(m)
    assert p == {"total": 2474, "backbone": 2362, "reader": 48, "film_spatial": 32, "logit_shift": 32}
    assert count_parameters_v3(off) == {"total": 2362, "backbone": 2362}
    assert not any(k.startswith(("phi", "head", "e_bar")) for k in off.state_dict())


def test_evaluation_memory_is_the_earlier_trials_as_a_set_and_the_average_recording_is_neutral():
    m, bank = _bank_model()
    m.eval()
    bank.refresh(m, update_centre=True)
    m._stale = False
    with torch.no_grad():
        emb = m.embed(bank.tokens(m, torch.arange(3 * L)))
        for row in (1, 20, 25, L + 7, 3 * L - 1):
            rec, k = divmod(row, L)
            assert torch.allclose(bank.pooled[row], emb[rec * L: rec * L + k].mean(0), atol=1e-5)
        assert torch.equal(bank.pooled[0], m.e_bar) and torch.equal(bank.pooled[2 * L], m.e_bar)
        assert torch.allclose(emb[:2 * L].mean(0), m.e_bar, atol=1e-6)            # the training recordings
        assert torch.allclose(bank.logp[:2 * L].mean(0), m.p_centre, atol=1e-6)
        assert torch.allclose(bank.d0[:2 * L].std(), m.d_scale)
        scale, shift, ls = m.levers(m.e_bar[None])
        assert torch.equal(scale, torch.ones(1, 16)) and torch.equal(shift, torch.zeros(1, 16))
        assert torch.equal(ls, torch.zeros(1, 2))
        # own memory, no memory, another row's memory; the levers are what the forward applies
        row = 2 * L + 20
        batch = {"x": bank.X[row:3 * L], "row": torch.arange(row, 3 * L)}
        own = m(batch)
        m.neutral = True
        none = m(batch)
        m.neutral = False
        assert torch.equal(none, m.backbone(batch["x"])) and not torch.allclose(own, none, atol=1e-4)
        assert not torch.allclose(m({**batch, "mem_row": batch["row"] - L}), own, atol=1e-4)
        scale, shift, ls = m.levers(bank.pooled[batch["row"]])
        assert torch.allclose(own, m.backbone(batch["x"], None, None, (scale, shift)) + ls, atol=1e-5)
        assert scale.min() >= math.exp(-1.5) and scale.max() <= math.exp(1.5)
        # the order of the earlier trials does not matter, and later trials do not matter
        perm = torch.arange(3 * L)
        g = torch.Generator().manual_seed(5)
        perm[2 * L:row] = 2 * L + torch.randperm(20, generator=g)
        X2 = bank.X[perm].clone()
        X2[row + 1:] = torch.randn(3 * L - row - 1, 26, 750, generator=g)
        b2 = MemoryBank(X2, L, train_recs=(0, 1))
        m.attach_bank(b2)
        b2.refresh(m, update_centre=False)
        m._stale = False
        assert torch.allclose(b2.pooled[row], bank.pooled[row], atol=1e-5)
        assert torch.allclose(m({"x": X2[row:row + 1], "row": torch.tensor([row])}), own[:1], atol=1e-5)
        assert not torch.allclose(b2.pooled[row + 3], bank.pooled[row + 3], atol=1e-5)
        with pytest.raises(ValueError):
            m({"x": X2[:1], "row": torch.tensor([3 * L])})


def test_training_reads_random_memories_without_gradient_into_the_tables_and_evaluation_reads_again():
    m, bank = _bank_model(heads=False)
    with pytest.raises(ValueError):
        m({"x": bank.X[:2], "row": torch.arange(2)})          # training mode before the first read
    m.start_epoch(0)
    assert bank.pooled is not None and not m._stale and m.training
    batch = {"x": bank.X[:8], "row": torch.arange(8), "y": torch.tensor([0, 1] * 4)}
    loss = torch.nn.functional.cross_entropy(m(batch), batch["y"])
    loss.backward()
    assert m.head_film.weight.grad.abs().sum() > 0 and m.head_logit.weight.grad.abs().sum() > 0
    assert m.phi.weight.grad.abs().sum() == 0             # zero heads: nothing reaches the reader's first layer yet
    assert m.backbone.conv_temporal.weight.grad.abs().sum() > 0
    assert not bank.logp.requires_grad and not bank.pooled.requires_grad and m._stale
    old, old_bar = bank.logp.clone(), m.e_bar.clone()
    with torch.no_grad():
        m.backbone.conv_temporal.weight.mul_(1.5)         # the weights moved
        m.head_film.weight.normal_(std=0.3)
        m.phi.weight.mul_(2.0)
    m.eval()
    with torch.no_grad():
        a = m({"x": bank.X[2 * L + 20:], "row": torch.arange(2 * L + 20, 3 * L)})     # first evaluation batch
    assert not m._stale and not torch.allclose(bank.logp, old) and not torch.allclose(m.e_bar, old_bar)
    state = {k: v.clone() for k, v in m.state_dict().items()}
    m.train()
    m({"x": bank.X[:8], "row": torch.arange(8)})          # random memories: two passes differ
    m.eval()
    assert m._stale
    m.load_state_dict(state)
    m.refresh_eval()
    with torch.no_grad():
        b = m({"x": bank.X[2 * L + 20:], "row": torch.arange(2 * L + 20, 3 * L)})
    assert torch.allclose(a, b, atol=1e-6)


def test_no_bank_and_loaded_weights():
    torch.manual_seed(0)
    m = build_model("adapt3", **KW)
    m.eval()
    with pytest.raises(ValueError):
        m({"x": torch.zeros(1, 26, 750), "row": torch.tensor([0])})
    m._stale = False
    m.load_state_dict(m.state_dict())
    assert m._stale
    with pytest.raises(ValueError):
        build_model("adapt3", n_outputs=3, **KW)


def test_derangement_has_no_fixed_point():
    for n in (2, 3, 6, 180):
        for seed in range(50):
            p = derangement(n, np.random.default_rng(seed))
            assert (p != np.arange(n)).all() and sorted(p.tolist()) == list(range(n))


# arms end to end (tiny data)

def _fake_subject(s, cfg=None, cache_dir=None):
    rng = np.random.default_rng(s)
    return {sess: {"X": rng.standard_normal((L, 26, 750)).astype(np.float32) * (1 + s / 10),
                   "y": np.array([0, 1] * (L // 2), np.int64),
                   "rest": rng.standard_normal((26, 1500)).astype(np.float32)}
            for sess in ("1", "2")}


@pytest.fixture
def tiny(monkeypatch):
    class Short(eegproj.train.TrainConfig):
        def __init__(self, **kw):
            super().__init__(**{"epochs": 2, "patience": 1, **kw})
    monkeypatch.setattr(eegproj.data, "load_subject", _fake_subject)
    monkeypatch.setattr(eegproj.train, "TrainConfig", Short)
    monkeypatch.setattr(eegproj.train, "get_device", lambda: torch.device("cpu"))


@pytest.mark.parametrize("arm", ["v3_off", "v3", "v3_band"])
def test_v3_arm_runs_scores_only_trials_after_the_first_20_and_reloads(tiny, tmp_path, arm):
    out = tmp_path / arm
    res = train_v3(arm, "dev0", 0, 5.0, out)
    assert res["epochs_run"] == 2 and res["checks"]["val_reproduced"]
    ps = pd.read_csv(out / "per_subject.csv")
    assert len(ps) == 9 and (ps.n_trials == L - N_REF).all()
    pr = pd.read_csv(out / "preds.csv.gz")
    assert len(pr) == 9 * (L - N_REF) and pr.trial.min() == N_REF + 1 and pr.trial.max() == L
    model, scaler, meta = load_checkpoint(out / "ckpt.pt")
    assert meta["model"] == "adapt3" and meta["band"] == (arm == "v3_band")
    assert model.conditioning == (arm != "v3_off") and meta["scored_trials"] == f"21-{L}"
    if arm == "v3_off":
        assert "pred_swap" not in pr and res["levers"] == {} and "acc_swap" not in ps
    else:
        assert (pr.donor != pr.subject).all() and sorted(pr.donor.unique()) == sorted(pr.subject.unique())
        assert (pr.sub_trial != pr.trial).all()
        for _, g in pr.groupby("subject"):
            assert sorted(g.sub_trial) == sorted(g.trial)                 # a derangement within the person
        assert {"acc_swap", "acc_neutral", "acc_sub", "acc_sub_base", "acc_zero"} <= set(ps.columns)
        assert res["levers"]["head_film_norm"] > 0


def test_a_reloaded_checkpoint_with_only_the_test_side_rebuilt_gives_the_stored_predictions(tiny, tmp_path,
                                                                                           monkeypatch):
    import scripts.adapt_v3 as a3
    monkeypatch.setattr(a3, "JOBS", tmp_path)
    train_v3("v3", "dev0", 0, 5.0, tmp_path / "v3" / "dev0_seed0")
    same, n = a3.recheck("v3", "dev0", 0)
    assert n == 9 * (L - N_REF) and all(v == n for v in same.values()), same


def test_v3_refuses_another_high_pass(tmp_path):
    with pytest.raises(SystemExit):
        train_v3("v3", "dev0", 0, 0.5, tmp_path / "x")


# the two code hazards (found by the review)

def test_tables_reject_unknown_and_negative_people():
    from eegproj.models.adapt2 import RefTable
    from eegproj.models.dial_adapt import DialTable
    x = torch.zeros(1, 26, 750)
    t = RestTable({1: np.zeros((26, 13), np.float32), 3: np.ones((26, 13), np.float32)})
    with pytest.raises(ValueError):
        t.lookup(torch.tensor([-1]))
    m = build_model("adapt", **KW)
    m.attach_rest(t)
    m.eval()
    with pytest.raises(ValueError):
        m({"x": x, "subject": torch.tensor([2])})          # a person without a row (NaN)
    with pytest.raises(ValueError):
        m({"x": x, "subject": torch.tensor([-1])})         # a fake person's id
    assert m({"x": x, "subject": torch.tensor([3])}).shape == (1, 2)
    S = np.tile(np.eye(26, dtype=np.float32), (13, 1, 1))
    m2 = build_model("adapt2", **KW)
    m2.attach_ref(RefTable({1: S, 2: S}, np.zeros((26, 13), np.float32), np.ones((26, 13), np.float32)))
    m2.eval()
    with pytest.raises(ValueError):
        m2({"x": x, "subject": torch.tensor([-1])})
    assert m2({"x": x, "subject": torch.tensor([2])}).shape == (1, 2)
    dt = DialTable({0: (np.zeros(4), np.zeros(26)), 2: (np.zeros(4), np.zeros(26))})
    with pytest.raises(ValueError):
        dt.lookup(torch.tensor([-1]))
    assert dt.lookup(torch.tensor([2]))[0].shape == (1, 4)
