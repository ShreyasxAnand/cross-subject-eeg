"""The device data path (DeviceBatches) must give the DataLoader's batches, in its order, with the same RNG use."""
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from eegproj import train as T
from eegproj.models import build_model
from eegproj.train import DeviceBatches, TrainConfig, TrialDataset, fit, make_batches


def _ds(n, seed=0, chans=3, times=5):
    rng = np.random.default_rng(seed)
    return TrialDataset(rng.normal(size=(n, chans, times)).astype(np.float32), rng.integers(0, 2, n),
                        rng.integers(1, 55, n))


def _same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("n", [130, 128, 64, 63])        # remainder / exact multiple / one batch / less than one
@pytest.mark.parametrize("drop_last", [True, False])
def test_shuffled_batches_and_generator_state_match_dataloader(n, drop_last):
    ds = _ds(n)
    g_ref, g_new = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    ref = DataLoader(ds, batch_size=64, shuffle=True, generator=g_ref, drop_last=drop_last)
    new = DeviceBatches(ds, 64, "cpu", shuffle=True, generator=g_new, drop_last=drop_last)
    assert len(ref) == len(new)
    for _ in range(4):                                     # several epochs: the order changes each one
        a, b = list(ref), list(new)
        assert len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
        assert torch.equal(g_ref.get_state(), g_new.get_state())


@pytest.mark.parametrize("n", [600, 512, 3])
def test_unshuffled_batches_and_global_rng_match_dataloader(n):
    ds = _ds(n)
    torch.manual_seed(3)
    a = list(DataLoader(ds, batch_size=256))
    s_ref = torch.get_rng_state()
    torch.manual_seed(3)
    b = list(DeviceBatches(ds, 256, "cpu"))
    assert torch.equal(s_ref, torch.get_rng_state())       # the DataLoader draws its _base_seed from the global RNG
    assert len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))


def test_fit_gives_identical_history_and_weights_on_both_paths():
    ds_tr, ds_va = _ds(200, 1, 4, 64), _ds(70, 2, 4, 64)
    out = []
    for on_device in (False, True):
        torch.manual_seed(0)
        model = build_model("eegnet", n_chans=4, n_times=64, sfreq=128.0)
        model, info = fit(model, ds_tr, ds_va, TrainConfig(epochs=4, patience=4, seed=5), torch.device("cpu"),
                          log_every=0, on_device=on_device)
        out.append((info, model.state_dict(), torch.get_rng_state()))
    (i0, w0, r0), (i1, w1, r1) = out
    assert i0 == i1
    assert all(torch.equal(w0[k], w1[k]) for k in w0)
    assert torch.equal(r0, r1)


def test_make_batches_falls_back_to_dataloader_when_data_do_not_fit(monkeypatch, capsys):
    ds = _ds(10)
    monkeypatch.setattr(T, "_room_on_device", lambda nbytes, device: (False, "test"))
    assert isinstance(make_batches(ds, 4, "cpu", on_device=True), DataLoader)
    assert "using DataLoader" in capsys.readouterr().out
    monkeypatch.setattr(T, "_room_on_device", lambda nbytes, device: (True, "test"))
    assert isinstance(make_batches(ds, 4, "cpu", on_device=True), DeviceBatches)
    assert isinstance(make_batches(ds, 4, "cpu", on_device=False), DataLoader)
