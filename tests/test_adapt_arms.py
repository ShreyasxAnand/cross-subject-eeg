"""The Adapt comparison arms of scripts/run_jobs.py run end to end (tiny random data, CPU, 2 epochs)."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

import eegproj.data
import eegproj.train
from eegproj.checkpoint import load_checkpoint
from scripts.run_jobs import train_one


def _fake_subject(s, cfg=None, cache_dir=None):
    rng = np.random.default_rng(s)
    return {sess: {"X": rng.standard_normal((6, 26, 750)).astype(np.float32) * (1 + s / 10),
                   "y": np.array([0, 1] * 3, np.int64),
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


@pytest.mark.parametrize("arm", ["ea", "reststd", "adapt_off", "adapt"])
def test_arm_runs_and_writes_results(tiny, tmp_path, arm):
    out = tmp_path / arm
    train_one(arm, "dev0", 0, 5.0, out)
    res = json.loads((out / "result.json").read_text())
    assert res["arm"] == arm and res["epochs_run"] == 2 and 0 <= res["test_acc"] <= 1
    ps = pd.read_csv(out / "per_subject.csv")
    assert len(ps) == 9
    model, scaler, meta = load_checkpoint(out / "ckpt.pt")
    if arm in ("adapt_off", "adapt"):
        assert meta["model"] == "adapt" and meta["model_kw"]["conditioning"] == (arm == "adapt")
        assert res["parameters"]["backbone"] == 2362
    if arm == "adapt":
        assert np.asarray(meta["rest_mean"]).shape == (26, 13) and meta["rest_windows_per_person"] == 9
        sw = pd.read_csv(out / "per_subject_swapped.csv")
        assert sorted(sw.subject) == sorted(ps.subject)
        assert (sw.subject != sw.donor).all() and sorted(sw.donor) == sorted(sw.subject)
        assert "test_acc_swapped" in res
    else:
        assert not (out / "per_subject_swapped.csv").exists()
