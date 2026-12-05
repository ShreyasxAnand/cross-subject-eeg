"""Plain-input batch: the v3 and twin arms with the whitening step removed and nothing else changed."""
import numpy as np
import pandas as pd
import pytest
import torch

import eegproj.data
import eegproj.train
from eegproj.checkpoint import load_checkpoint
from eegproj.data import PreprocConfig
from eegproj.folds import ALL_SUBJECTS, ChannelScaler, dev_folds
from scripts.adapt_v3 import N_REF, build, prepare, train_v3
from scripts.run_jobs import ARMS, PLAIN_ARMS
from scripts.twin import train_twin

L = 26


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


def test_plain_prepare_returns_the_trials_unchanged():
    X = np.random.default_rng(0).standard_normal((30, 26, 750)).astype(np.float32)
    for causal in (False, True):
        assert np.array_equal(prepare(X, 250.0, False, causal, plain=True), X)
    assert not np.allclose(prepare(X, 250.0, False, False), X)                    # the default still whitens


def test_plain_build_is_the_scaled_raw_trials_in_the_same_rows(tiny):
    fold = dev_folds(ALL_SUBJECTS, n_val=5)[0]
    data = build("v3_off", fold, PreprocConfig(l_freq=5.0), torch.device("cpu"), plain=True)
    Xtr = np.concatenate([_fake_subject(s)["1"]["X"] for s in fold.train])
    sc = ChannelScaler().fit(Xtr)                                                 # arm A's scaler: raw training trials
    assert np.allclose(data["X"][: len(Xtr)].numpy(), sc.transform(Xtr), atol=1e-6)
    s_te = fold.test[0]
    first = (len(fold.train) + len(fold.val)) * L
    assert np.allclose(data["X"][first: first + L].numpy(), sc.transform(_fake_subject(s_te)["2"]["X"]), atol=1e-6)
    assert int(data["pos"][data["te_rows"]].min()) == N_REF and len(data["te_rows"]) == 9 * (L - N_REF)
    assert len(data["tr_rows"]) == len(fold.train) * L                            # all trials of session 1 trained on


@pytest.mark.parametrize("arm", ["plain_off", "plain_v3"])
def test_plain_v3_arms_run_and_score_only_trials_after_the_first_20(tiny, tmp_path, arm):
    res = train_v3(arm, "dev0", 0, 5.0, tmp_path / arm)
    assert res["arm"] == arm and res["epochs_run"] == 2 and res["checks"]["val_reproduced"]
    pr = pd.read_csv(tmp_path / arm / "preds.csv.gz")
    assert len(pr) == 9 * (L - N_REF) and pr.trial.min() == N_REF + 1
    model, _, meta = load_checkpoint(tmp_path / arm / "ckpt.pt")
    assert meta["plain"] and meta["train_whitening"] == "none" and meta["arm"] == arm
    assert model.conditioning == (arm == "plain_v3") and ("pred_swap" in pr) == (arm == "plain_v3")


def test_plain_twin_runs_and_is_odd(tiny, tmp_path):
    res = train_twin("dev0", 0, 5.0, tmp_path / "t", plain=True)
    assert res["arm"] == "plain_twin" and res["checks"]["val_reproduced"] and res["checks"]["odd_max_abs"] < 1e-4
    _, _, meta = load_checkpoint(tmp_path / "t" / "ckpt.pt")
    assert meta["plain"] and meta["arm"] == "plain_twin" and meta["test_whitening"] == "none"
    assert pd.read_csv(tmp_path / "t" / "per_subject.csv").arm.eq("plain_twin").all()


def test_plain_arms_are_job_arms():
    assert set(PLAIN_ARMS) <= set(ARMS)
