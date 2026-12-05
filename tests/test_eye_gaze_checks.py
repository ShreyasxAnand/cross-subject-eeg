"""Stage 1 at 5 Hz: HEOG regression versions and the hp5 band-shuffle preset."""
import numpy as np

from scripts.sim_band_profile import BANDS, HP5_BANDS, Shuffler, conditions
from scripts.eye_gaze_checks import heog_versions


def _toy(n=40, c=5, t=200, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n // 2)
    step = np.where(np.arange(t) > 50, 1.0, 0.0)
    H = (np.where(y == 0, 8.0, -8.0)[:, None] * step[None]) + rng.standard_normal((n, t))   # class-locked "gaze"
    b_true = np.linspace(0.1, 0.5, c)
    brain = rng.standard_normal((n, c, t))
    return b_true[None, :, None] * H[:, None, :] + brain, H, y, b_true


def test_own_removes_the_heog_component_and_finds_b():
    X, H, y, b_true = _toy()
    v, b = heog_versions(X, H, y)
    assert np.allclose(b, b_true, atol=0.02)
    d = lambda Z: Z[y == 0].mean(axis=(0, 2)) - Z[y == 1].mean(axis=(0, 2))
    assert np.all(np.abs(d(X)) > 1.0)                    # class difference carried by the eye term
    assert np.all(np.abs(d(v["own"])) < 0.1)             # gone after regression


def test_controls_keep_the_class_locked_eye_waveform():
    X, H, y, b_true = _toy()
    v, _ = heog_versions(X, H, y)
    d = lambda Z: Z[y == 0].mean(axis=(0, 2)) - Z[y == 1].mean(axis=(0, 2))
    for k in ("control", "control2"):
        assert np.allclose(d(v[k]), d(X), rtol=0.1)      # class difference restored
    # trial-to-trial HEOG fluctuations removed in the control as in "own"
    resid = lambda Z: (Z - Z[y == 0].mean(0, keepdims=True) * (y == 0)[:, None, None]
                       - Z[y == 1].mean(0, keepdims=True) * (y == 1)[:, None, None]).var()
    assert resid(v["control"]) < 0.9 * resid(X)
    assert abs(resid(v["control"]) - resid(v["own"])) < 0.05 * resid(v["own"])


def test_hp5_preset_conditions_and_masks():
    conds = conditions("hp5")
    names = [c["name"] for c in conds]
    for b in ("lt5", "5-8", "8-13", "13-15"):
        for kind in ("across", "within"):
            assert f"{b}|{kind}" in names and f"{b}|{kind}|early" in names and f"{b}|{kind}|late" in names
    assert len(conds) == 24
    sh = Shuffler(conds, 750, 250.0, 0.5)
    total = sh.masks["lt5"] + sh.masks["5-8"] + sh.masks["8-13"] + sh.masks["13-15"] + sh.masks["15+"]
    assert np.allclose(total, 1.0)                       # the hp5 bands tile the spectrum with 13-15 and 15+
    assert set(HP5_BANDS).isdisjoint(BANDS)
