"""Cheap checks: running / sliding references, Ledoit-Wolf shrinkage, batch-norm statistics."""
import numpy as np
import torch

from eegproj.align import align, ea_matrix, reference_matrix
from eegproj.models import build_model
from scripts.eval_checks import adapt_bn, ledoit_wolf_reference, person_inputs, running_matrices

RNG = np.random.default_rng(0)


def test_running_reference_uses_only_earlier_trials():
    X = RNG.standard_normal((30, 4, 50)) * RNG.uniform(0.5, 2, 4)[None, :, None]
    W = running_matrices(X)
    assert W.shape == (10, 4, 4)
    assert np.allclose(W[0], ea_matrix(X[:20]), atol=1e-10)                 # trial 21: the first-20 reference
    assert np.allclose(W[5], ea_matrix(X[:25]), atol=1e-10)
    Y = X.copy()
    Y[25:] *= 3                                                             # change trials 26 onwards
    assert np.allclose(running_matrices(Y)[:6], W[:6])                      # trials up to 26 unaffected
    Ww = running_matrices(X, window=20)
    assert np.allclose(Ww[0], W[0]) and np.allclose(Ww[7], ea_matrix(X[7:27]), atol=1e-10)


def test_ledoit_wolf_properties():
    x = RNG.standard_normal((4, 50))
    same = np.stack([x] * 20)
    R, rho = ledoit_wolf_reference(same)
    assert rho < 1e-20 and np.allclose(R, np.einsum("ct,dt->cd", x, x) / 50)
    X = RNG.standard_normal((5, 4, 10))                                     # few short trials: noisy
    R, rho = ledoit_wolf_reference(X)
    R0 = np.einsum("nct,ndt->cd", X, X) / 50
    assert 0 < rho <= 1 and np.isclose(np.trace(R), np.trace(R0))
    assert np.allclose(R, (1 - rho) * R0 + rho * np.trace(R0) / 4 * np.eye(4))


def test_person_inputs_match_the_jobs_definitions():
    X = (RNG.standard_normal((200, 4, 60)) * RNG.uniform(0.5, 2, 4)[None, :, None]).astype(np.float32)
    inp, rho = person_inputs(X)
    assert np.array_equal(inp["none"][0], X[20:]) and np.array_equal(inp["none"][1], X[:20])
    W = reference_matrix(X[:20])
    assert np.array_equal(inp["first20"][0], align(X[20:], W)) and np.array_equal(inp["first20"][1], align(X[:20], W))
    assert np.allclose(inp["all200"][0], align(X, ea_matrix(X))[20:], atol=1e-5)
    assert np.allclose(inp["run"][0][0], inp["first20"][0][0], atol=1e-4)  # trial 21: same reference
    assert all(v[0].shape == (180, 4, 60) and v[0].dtype == np.float32 for v in inp.values())


def test_adapt_bn_uses_the_reference_batch_statistics_and_leaves_the_model_alone():
    torch.manual_seed(0)
    m = build_model("eegnet", n_chans=26, n_times=750, sfreq=250.0).eval()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    x_ref = torch.randn(20, 26, 750) * 3 + 1
    seen = {}
    h = m.bnorm_temporal.register_forward_hook(lambda mod, inp, out: seen.setdefault("x", inp[0].detach()))
    with torch.no_grad():
        m(x_ref)
    h.remove()
    m2 = adapt_bn(m, x_ref)
    x = seen["x"]
    assert torch.allclose(m2.bnorm_temporal.running_mean, x.mean(dim=(0, 2, 3)), atol=1e-4)
    assert torch.allclose(m2.bnorm_temporal.running_var, x.var(dim=(0, 2, 3), unbiased=True), rtol=1e-4)
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())      # original untouched
    assert not m2.training and not any(mod.training for mod in m2.modules())
    with torch.no_grad():
        assert torch.equal(m2(x_ref), m2(x_ref))                                  # dropout off
        assert not torch.allclose(m2(x_ref), m(x_ref))
    for k in ("bnorm_temporal.weight", "bnorm_temporal.bias"):                    # learned affine kept
        assert torch.equal(m2.state_dict()[k], before[k])
