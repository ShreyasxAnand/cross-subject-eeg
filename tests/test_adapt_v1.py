"""Adapt network (Stage 4): backbone equals the baseline EEGNet, neutral start, rest lookup, label-free transforms."""
import numpy as np
import torch

from eegproj.align import ea_matrix, euclidean_align, rescale_by_rest_std
from eegproj.models import build_model
from eegproj.models.adapt import AdaptNet, RestTable, count_parameters
from eegproj.rest_features import (BIN_EDGES, RestStandardiser, fold_rest_features, full_features,
                                   window_features)

KW = {"n_chans": 26, "n_times": 750, "sfreq": 250.0}


def _pair(seed=0):
    torch.manual_seed(seed)
    ref = build_model("eegnet", **KW)
    torch.manual_seed(seed)
    own = build_model("adapt", conditioning=False, **KW)
    return ref, own


def _ref_weights(ref):
    """braindecode EEGNet parameters and buffers in AdaptNet.backbone's naming."""
    sd = {k.replace("parametrizations.weight.original", "weight"): v for k, v in ref.state_dict().items()}
    return {k.replace("final_layer.", ""): v for k, v in sd.items()}


def test_backbone_init_equals_braindecode_eegnet_for_the_same_seed():
    for seed in (0, 1, 7):
        ref, own = _pair(seed)
        r = _ref_weights(ref)
        o = {k.replace("backbone.", "").replace("parametrizations.weight.original", "weight"): v
             for k, v in own.state_dict().items()}
        assert set(r) == set(o)
        for k in r:
            assert torch.equal(r[k], o[k]), k
        assert count_parameters(own)["total"] == sum(p.numel() for p in ref.parameters())


def test_backbone_outputs_equal_braindecode_in_train_and_eval_mode():
    ref, own = _pair(3)
    x = torch.randn(16, 26, 750)
    ref.eval(); own.eval()
    assert torch.allclose(ref(x), own({"x": x}), atol=1e-6)
    ref.train(); own.train()
    torch.manual_seed(11); a = ref(x)
    torch.manual_seed(11); b = own({"x": x})
    assert torch.allclose(a, b, atol=1e-6)
    # Max-norm constraint on the spatial convolution acts the same way after a large update.
    with torch.no_grad():
        ref.conv_spatial.parametrizations.weight.original.mul_(50)
        own.backbone.conv_spatial.parametrizations.weight.original.mul_(50)
    ref.eval(); own.eval()
    assert torch.allclose(ref(x), own({"x": x}), atol=1e-5)


def test_conditioned_model_starts_as_plain_eegnet():
    torch.manual_seed(5)
    off = build_model("adapt", conditioning=False, **KW)
    torch.manual_seed(5)
    on = build_model("adapt", conditioning=True, **KW)
    for k, v in off.state_dict().items():                 # same backbone weights (backbone built first)
        assert torch.equal(v, on.state_dict()[k])
    on.attach_rest(RestTable({3: np.random.randn(26, 13), 9: np.random.randn(26, 13)}))
    x = torch.randn(8, 26, 750)
    s = torch.tensor([3, 9] * 4)
    off.eval(); on.eval()
    assert torch.equal(off({"x": x, "subject": s}), on({"x": x, "subject": s}))
    gain, (st, ht), (ss, hs) = on.condition(on.rest.lookup(s))
    assert torch.equal(gain, torch.ones(8, 26)) and torch.equal(st, torch.ones(8, 8)) and torch.equal(ht, torch.zeros(8, 8))
    assert torch.equal(ss, torch.ones(8, 16)) and torch.equal(hs, torch.zeros(8, 16))
    p = count_parameters(on)
    assert p["total"] == p["backbone"] + p["encoder"] + p["gain"] + p["film_temporal"] + p["film_spatial"]


def test_conditioning_changes_output_once_trained_and_depends_on_the_person():
    torch.manual_seed(0)
    m = build_model("adapt", **KW)
    with torch.no_grad():
        for lin in (m.gain, m.film_temporal, m.film_spatial):
            lin.weight.normal_()
    m.attach_rest(RestTable({1: np.random.randn(26, 13), 2: np.random.randn(26, 13)}))
    m.eval()
    x = torch.randn(1, 26, 750).repeat(2, 1, 1)
    out = m({"x": x, "subject": torch.tensor([1, 2])})
    assert not torch.allclose(out[0], out[1])


def test_rest_table_resamples_training_rows_only_and_unknown_people_are_nan():
    tw = {s: np.random.randn(9, 26, 13).astype(np.float32) for s in (1, 4)}
    fixed = {7: np.random.randn(26, 13).astype(np.float32)}
    t = RestTable(fixed, tw, seed=0)
    seen = set()
    for _ in range(50):
        t.resample()
        row = t.lookup(torch.tensor([1]))[0].numpy()
        k = [i for i in range(9) if np.array_equal(row, tw[1][i])]
        assert len(k) == 1
        seen.add(k[0])
        assert np.array_equal(t.lookup(torch.tensor([7]))[0].numpy(), fixed[7])
    assert len(seen) > 5
    assert torch.isnan(t.lookup(torch.tensor([2]))).all()
    a = RestTable(fixed, tw, seed=3); b = RestTable(fixed, tw, seed=3)
    for _ in range(5):
        a.resample(); b.resample()
        assert torch.equal(a.table.nan_to_num(-99), b.table.nan_to_num(-99))


def test_rest_features_shapes_bins_and_standardiser():
    assert len(BIN_EDGES) - 1 == 13 and BIN_EDGES[0] == 5 and BIN_EDGES[-1] == 31
    rng = np.random.default_rng(0)
    sf = 250.0
    t = np.arange(15000) / sf
    rest = rng.standard_normal((26, 15000)).astype(np.float32)
    rest[3] += 5 * np.sin(2 * np.pi * 10.25 * t)          # 10 Hz rhythm on channel 3 -> bin [9, 11)
    w = window_features(rest, sf)
    f = full_features(rest, sf)
    assert w.shape == (9, 26, 13) and f.shape == (26, 13)
    assert f[3].argmax() == 2 and f[3, 2] > f[4, 2] + 0.5
    tw, fixed, sc = fold_rest_features(lambda s, sess: rest * (1 + s), [1, 2], [3], sf)
    allw = np.concatenate(list(tw.values()))
    assert np.allclose(allw.mean(0), 0, atol=1e-4) and np.allclose(allw.std(0), 1, atol=1e-3)
    assert fixed[3].shape == (26, 13)


def test_euclidean_alignment_whitens_the_mean_covariance():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((6, 6))
    X = np.einsum("cd,ndt->nct", A, rng.standard_normal((40, 6, 300))).astype(np.float32)
    Z = euclidean_align(X)
    R = np.einsum("nct,ndt->cd", Z.astype(np.float64), Z) / (Z.shape[0] * Z.shape[2])
    assert np.allclose(R, np.eye(6), atol=1e-4)
    M = ea_matrix(X)
    assert np.allclose(M, M.T)


def test_rescale_by_rest_std():
    rng = np.random.default_rng(2)
    rest = rng.standard_normal((4, 1000)) * np.array([1, 2, 3, 4])[:, None]
    X = rng.standard_normal((5, 4, 50)).astype(np.float32)
    Z = rescale_by_rest_std(X, rest)
    assert np.allclose(Z * rest.std(axis=1)[None, :, None], X, atol=1e-5)


def test_fit_is_bitwise_equal_to_eegnet_when_the_max_norm_binds():
    """A few epochs of fit at lr 0.2 (spatial max-norm binds) give the same history
    and weights for braindecode's EEGNet and the Adapt backbone with conditioning off."""
    from eegproj.train import TrainConfig, TrialDataset, fit
    rng = np.random.default_rng(0)
    X = rng.standard_normal((96, 26, 750)).astype(np.float32)
    y = rng.integers(0, 2, 96).astype(np.int64)
    ds = TrialDataset(X, y, np.repeat(np.arange(1, 5), 24))
    out = []
    for name, kw in (("eegnet", {}), ("adapt", {"conditioning": False})):
        torch.manual_seed(0)
        m = build_model(name, **KW, **kw)
        cfg = TrainConfig(epochs=2, lr=0.2, patience=5, seed=0)
        m, info = fit(m, ds, ds, cfg, torch.device("cpu"), log_every=0, on_device=False)
        w = m.conv_spatial.weight if name == "eegnet" else m.backbone.conv_spatial.weight
        out.append((info["history"], w.detach().clone()))
    assert out[0][0] == out[1][0]
    assert torch.equal(out[0][1], out[1][1])
    assert out[0][1].reshape(16, -1).norm(dim=1).max() <= 1.0 + 1e-5
