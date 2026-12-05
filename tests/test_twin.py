"""Mirror-twin EEGNet: the mirror map, exact oddness, one pass equals two passes, the symmetric scaler,
whitening commutes with the mirror, parameter count, initial weights, a training step."""
import numpy as np
import pytest
import torch

from eegproj.align import align, euclidean_align, reference_matrix
from eegproj.channels import CHANNELS, MIDLINE, mirror_index
from eegproj.folds import ChannelScaler
from eegproj.models import build_model
from eegproj.models.adapt import EEGNetBackbone
from eegproj.models.twin import MirrorTwinNet, count_parameters_twin
from scripts.twin import run_median, symmetric_scaler

KW = {"n_chans": 26, "n_times": 750, "sfreq": 250.0}


def _model(seed=0, jitter=True):
    torch.manual_seed(seed)
    m = build_model("twin", **KW)
    if jitter:                         # move every batch norm away from its neutral start, so the tests are not trivial
        with torch.no_grad():
            for mod in m.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.weight.uniform_(0.5, 1.5)
                    mod.bias.uniform_(-0.5, 0.5)
                    mod.running_mean.uniform_(-0.3, 0.3)
                    mod.running_var.uniform_(0.5, 1.5)
    return m.eval()


def test_mirror_index_is_a_swap_of_named_pairs():
    m = mirror_index()
    assert len(m) == 26 and sorted(m) == list(range(26))
    assert all(m[m[i]] == i for i in range(26))
    assert [CHANNELS[i] for i in range(26) if m[i] == i] == [c for c in CHANNELS if c in MIDLINE]
    assert CHANNELS[m[CHANNELS.index("C3")]] == "C4" and CHANNELS[m[CHANNELS.index("FC5")]] == "FC6"
    assert CHANNELS[m[CHANNELS.index("CP1")]] == "CP2" and CHANNELS[m[CHANNELS.index("P4")]] == "P3"
    with pytest.raises(ValueError):
        mirror_index(["C3", "T7"])


def test_decision_flips_exactly_under_the_mirror():
    m = _model()
    x = torch.randn(32, 26, 750)
    with torch.no_grad():
        lo, lo_m = m(x), m(x[:, m.mirror])
    d, d_m = lo[:, 1] - lo[:, 0], lo_m[:, 1] - lo_m[:, 0]
    assert d.abs().mean() > 1e-3                                   # not a dead network
    assert torch.allclose(d_m, -d, atol=1e-5)
    assert torch.allclose(lo[:, 0], -lo[:, 1])                     # logits = [-d/2, +d/2]
    sym = x + x[:, m.mirror]                                       # a mirror-symmetric trial has no side
    with torch.no_grad():
        assert m(sym).abs().max() < 1e-5


def test_one_pass_equals_the_body_run_on_the_trial_and_on_its_mirror():
    m = _model(1)
    x = torch.randn(16, 26, 750)
    with torch.no_grad():
        assert torch.allclose(m(x), m.two_pass(x), atol=1e-5)
        s_direct, s_mirror = m.scores(x)
        s_direct_m, s_mirror_m = m.scores(x[:, m.mirror])
    assert torch.allclose(s_direct, s_mirror_m, atol=1e-5) and torch.allclose(s_mirror, s_direct_m, atol=1e-5)


def test_parameter_count_and_no_bias():
    m = _model(jitter=False)
    n = count_parameters_twin(m)
    assert n == {"total": 2184, "backbone": 2008, "score": 176}
    eegnet = EEGNetBackbone(**KW)
    assert sum(p.numel() for p in eegnet.parameters() if p.requires_grad) == 2362
    assert not any(k.endswith("conv_classifier.weight") or k.endswith("conv_classifier.bias") for k in m.state_dict())


def test_initial_weights_are_the_controls_and_start_as_its_odd_part():
    torch.manual_seed(3)
    ref = EEGNetBackbone(**KW).eval()
    torch.manual_seed(3)
    m = build_model("twin", **KW).eval()
    sd = ref.state_dict()
    for k, v in m.backbone.state_dict().items():
        assert torch.equal(v, sd[k]), k
    x = torch.randn(8, 26, 750)
    with torch.no_grad():
        bb = ref

        def d_ref(z):
            h = bb.conv_spatial(bb.bnorm_temporal(bb.conv_temporal(z.unsqueeze(1))))
            h = bb.pool_1(torch.nn.functional.elu(bb.bnorm_1(h)))
            h = bb.bnorm_2(bb.conv_separable_point(bb.conv_separable_depth(h)))
            o = bb.conv_classifier(bb.pool_2(torch.nn.functional.elu(h))).flatten(1)
            return o[:, 1] - o[:, 0]

        odd_part = (d_ref(x) - d_ref(x[:, m.mirror])) / 2
        tw = m(x)
    assert torch.allclose(tw[:, 1] - tw[:, 0], odd_part, atol=1e-5)


def test_bad_mirror_is_refused():
    with pytest.raises(ValueError):
        MirrorTwinNet(**KW, mirror=list(range(1, 26)) + [0])       # a cycle, not a swap of pairs
    with pytest.raises(ValueError):
        MirrorTwinNet(**KW, mirror=list(range(25)))


def test_symmetric_scaler_commutes_with_the_mirror():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((6, 26, 100)) * rng.uniform(0.5, 2.0, (1, 26, 1))
    m = mirror_index()
    sym = symmetric_scaler(ChannelScaler().fit(X), m)
    assert np.all(sym.mean_ == 0) and np.allclose(sym.std_, sym.std_[:, m])
    assert np.allclose(sym.transform(X[:, m]), sym.transform(X)[:, m], atol=1e-6)


def test_whitening_commutes_with_the_mirror():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((26, 26))
    X = np.einsum("cd,ndt->nct", A, rng.standard_normal((30, 26, 300))).astype(np.float32)
    m = mirror_index()
    assert np.allclose(euclidean_align(X[:, m]), euclidean_align(X)[:, m], atol=1e-4)
    W, Wm = reference_matrix(X[:20]), reference_matrix(X[:20][:, m])
    assert np.allclose(align(X[:, m], Wm), align(X, W)[:, m], atol=1e-4)


def test_a_training_step_lowers_the_loss_and_keeps_oddness():
    torch.manual_seed(0)
    m = build_model("twin", **KW).train()
    x = torch.randn(64, 26, 750)
    y = (x[:, CHANNELS.index("C4")].pow(2).mean(1) > x[:, CHANNELS.index("C3")].pow(2).mean(1)).long()
    x[y == 1, CHANNELS.index("C4")] *= 2.0                         # a lateralised power difference
    x[y == 0, CHANNELS.index("C3")] *= 2.0
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(m(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 0.05
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    m.eval()
    with torch.no_grad():
        lo, lo_m = m(x), m(x[:, m.mirror])
    assert torch.allclose(lo_m[:, 1] - lo_m[:, 0], -(lo[:, 1] - lo[:, 0]), atol=1e-4)


def test_run_median_is_causal():
    d = np.arange(30, dtype=float)
    t = run_median(d, warm=10)
    assert np.all(t[:10] == 0) and t[10] == np.median(d[:10]) and t[29] == np.median(d[:29])
    d2 = d.copy()
    d2[20:] = 1000.0
    assert np.array_equal(run_median(d2, warm=10)[:21], t[:21])   # later trials do not change earlier thresholds
