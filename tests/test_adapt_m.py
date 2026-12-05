"""Dial-conditioned Adapt: dials, standardiser, model, table, oracle helpers, the dial arm end to end."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

import eegproj.data
import eegproj.train
from eegproj.dials import GLOBAL, DialStandardiser, rest_dials, window_starts
from eegproj.measure import measure_person
from eegproj.models import build_model
from eegproj.models.dial_adapt import DialTable, count_parameters_dial
from eegproj.train import TrialDataset, make_batches, predict

KW = {"n_chans": 26, "n_times": 750, "sfreq": 250.0}
RNG = np.random.default_rng(0)


def _rest(seed=0, n=15000):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 250.0
    x = np.cumsum(rng.standard_normal((26, n)), axis=1) * 0.05 + rng.standard_normal((26, n))
    x[[8, 12]] += 3 * np.sin(2 * np.pi * 10.5 * t)          # some mu-like rhythm at C3 / C4 positions
    return x.astype(np.float32)


def test_rest_dials_equal_measure_person_rest_part_and_use_no_trials():
    rest = _rest()
    m = rest_dials(rest)
    X = RNG.standard_normal((40, 26, 750))
    y = np.array([0, 1] * 20)
    full = measure_person({"rest": rest, "X": X, "y": y})
    for k in GLOBAL:
        assert (np.isnan(m[k]) and np.isnan(full[k])) or m[k] == full[k]
    assert m["peak_found"] == float(np.isfinite(m["mu_freq"])) and m["power"].shape == (26,)
    assert len(window_starts(15000)) == 41


def _row(mu=10.0, h=0.5, sl=1.2, p=None):
    return {"mu_freq": mu, "mu_height": h, "noise_slope": sl, "peak_found": float(np.isfinite(mu)),
            "power": np.zeros(26) if p is None else p}


def test_standardiser_fills_missing_with_the_training_mean_and_keeps_the_flag():
    rows = [_row(9.0, 0.2, 1.0, RNG.standard_normal(26)), _row(11.0, 0.6, 1.4, RNG.standard_normal(26)),
            _row(np.nan, np.nan, 1.2, RNG.standard_normal(26))]
    st = DialStandardiser().fit(rows)
    assert np.allclose(st.fill_, [10.0, 0.4, 1.2])
    g, p = st.transform(_row(np.nan, np.nan, 1.2, rows[0]["power"]))
    assert g.shape == (4,) and g[3] == 0 and np.allclose(g[:3], 0, atol=1e-6)   # filled = training mean -> 0
    g, _ = st.transform(rows[0])
    assert g[3] == 1 and g[0] < 0
    G = np.stack([st.transform(r)[0][:3] for r in rows])
    assert np.allclose(G.mean(0), 0, atol=1e-6) and np.allclose(G.std(0), 1, atol=1e-5)
    with pytest.raises(ValueError):
        DialStandardiser().fit([_row(), _row()])


def test_neutral_start_equals_eegnet_and_conditioning_moves_it_once_trained():
    torch.manual_seed(5)
    ref = build_model("eegnet", **KW).eval()
    torch.manual_seed(5)
    m = build_model("dial_adapt", **KW).eval()
    x = torch.randn(4, 26, 750)
    batch = {"x": x, "glob": torch.randn(4, 4), "power": torch.randn(4, 26)}
    assert torch.allclose(ref(x), m(batch), atol=1e-6)
    p = count_parameters_dial(m)
    assert p["backbone"] == 2362 and p["gain"] == 2 and p["total"] == 2362 + 148 + 2 + 80 + 160
    with torch.no_grad():
        m.gain.weight.fill_(0.5); m.film_spatial.weight.normal_()
    assert not torch.allclose(ref(x), m(batch), atol=1e-4)
    g, _, _ = m.condition(batch["glob"], batch["power"])
    assert torch.allclose(g, 1 + 0.5 * batch["power"])                       # one shared gain layer


def test_dial_table_windows_unknown_rows_and_set_rows():
    fixed = {5: (np.ones(4, np.float32), np.ones(26, np.float32))}
    wins = {1: (np.arange(41 * 4, dtype=np.float32).reshape(41, 4), np.zeros((41, 26), np.float32)),
            2: (-np.ones((41, 4), np.float32), np.ones((41, 26), np.float32))}
    a, b = DialTable(fixed, wins, seed=3), DialTable(fixed, wins, seed=3)
    assert torch.equal(a.glob, b.glob, ) if not torch.isnan(a.glob).any() else torch.equal(
        torch.nan_to_num(a.glob), torch.nan_to_num(b.glob))
    seen = set()
    for _ in range(30):
        a.resample()
        seen.add(int(a.glob[1, 0].item()) // 4)
    assert len(seen) > 10 and torch.equal(a.glob[5], torch.ones(4))
    assert torch.isnan(a.glob[0]).all()
    m = build_model("dial_adapt", **KW).eval()
    m.attach_dials(a)
    with pytest.raises(ValueError):
        m({"x": torch.randn(1, 26, 750), "subject": torch.tensor([0])})
    old = a.set_rows([5], torch.zeros(1, 4), torch.zeros(1, 26))
    assert torch.equal(a.glob[5], torch.zeros(4))
    a.set_rows([5], *old)
    assert torch.equal(a.glob[5], torch.ones(4))


def test_oracle_helpers():
    from scripts.adapt_m import derangement, true_dials
    d = derangement(np.arange(10, 70), np.random.default_rng(1))
    assert sorted(d) == list(range(10, 70)) and sorted(d.values()) == list(range(10, 70))
    assert all(k != v for k, v in d.items())
    fakes = pd.DataFrame({"mu_freq": RNG.uniform(8, 13, 30), "mu_uv": RNG.uniform(1.5, 6, 30),
                          "noise_slope": RNG.uniform(0.5, 2, 30),
                          **{f"loggain{c:02d}": RNG.normal(0, 0.1, 30) for c in range(26)}})
    mask = np.arange(30) < 20
    g, p = true_dials(fakes, mask)
    assert g.shape == (30, 4) and p.shape == (30, 26) and (g[:, 3] == 1).all()
    assert np.allclose(g[mask, :3].mean(0), 0, atol=1e-6) and np.allclose(p[mask].std(0), 1, atol=1e-5)


def test_from_tensors_dataset_batches_like_a_numpy_one():
    X = RNG.standard_normal((50, 26, 750)).astype(np.float32)
    y = RNG.integers(0, 2, 50)
    s = np.zeros(50, np.int64)
    a = TrialDataset(X, y, s)
    b = TrialDataset.from_tensors(torch.from_numpy(X), torch.from_numpy(y), torch.from_numpy(s))
    m = build_model("eegnet", **KW).eval()
    pa = predict(m, make_batches(a, 16, "cpu"), "cpu")
    pb = predict(m, make_batches(b, 16, "cpu"), "cpu")
    assert all(np.array_equal(u, v) for u, v in zip(pa, pb))


def _fake_subject(s, cfg=None, cache_dir=None):
    rng = np.random.default_rng(s)
    return {sess: {"X": rng.standard_normal((26, 26, 750)).astype(np.float32) * (1 + s / 10),
                   "y": np.array([0, 1] * 13, np.int64), "rest": rng.standard_normal((26, 15000)).astype(np.float32)}
            for sess in ("1", "2")}


def _fake_dials():
    D = {}
    for s in range(1, 55):
        rng = np.random.default_rng(100 + s)
        for sess, parts in (("1", ["full", "h1", "h2"] + [f"w{k:02d}" for k in range(41)]), ("2", ["full", "h1", "h2"])):
            for part in parts:
                mu = np.nan if (s % 7 == 0) else rng.uniform(8, 13)
                D[(s, sess, part)] = _row(mu, rng.uniform(0, 1), rng.uniform(0.8, 1.8), rng.standard_normal(26))
    return D


@pytest.fixture
def tiny(monkeypatch):
    import scripts.adapt_m as da

    class Short(eegproj.train.TrainConfig):
        def __init__(self, **kw):
            super().__init__(**{"epochs": 2, "patience": 1, **kw})
    monkeypatch.setattr(eegproj.data, "load_subject", _fake_subject)
    monkeypatch.setattr(eegproj.train, "TrainConfig", Short)
    monkeypatch.setattr(eegproj.train, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(da, "load_dials", _fake_dials)


def test_arm_T_runs_scores_trials_after_20_and_evaluates_swapped_and_average(tiny, tmp_path):
    from eegproj.checkpoint import load_checkpoint
    from scripts.adapt_m import train_dial
    out = tmp_path / "dial"
    train_dial("dev0", 0, 5.0, out)
    res = json.loads((out / "result.json").read_text())
    assert res["epochs_run"] == 2 and "gain_abs_dev_median" in res["conditioning"]
    for fn in ("per_subject.csv", "per_subject_swapped.csv", "per_subject_average.csv"):
        ps = pd.read_csv(out / fn)
        assert len(ps) == 9 and (ps.n_trials == 6).all()                    # 26 trials - 20
    sw = pd.read_csv(out / "per_subject_swapped.csv")
    assert (sw.subject != sw.donor).all() and sorted(sw.donor) == sorted(sw.subject)
    model, scaler, meta = load_checkpoint(out / "ckpt.pt")
    assert meta["model"] == "dial_adapt" and meta["rest_windows_per_person"] == 41
    with pytest.raises(SystemExit):
        train_dial("dev0", 0, 0.5, tmp_path / "bad")
