"""Realism fixes: all off = old simulator exactly; each fix does what it says."""
from dataclasses import replace

import mne
import numpy as np
import pytest
from scipy import signal

from eegproj.data import PreprocConfig
from eegproj.sim import Dials, Realism, sample_dials, simulate_person
from tests.test_sim import C3, C4, QUIET, toy_head
from tests.test_sim_beta import N, REST, _expected, _hashes, _old_dials


@pytest.mark.parametrize("s", range(3))
def test_all_fixes_off_reproduces_old_output_exactly(s):
    case = f"sampled_generator_seed{s}"
    rng = np.random.default_rng(s)
    d = sample_dials(rng)
    p = simulate_person(d, toy_head(), n_trials=N, rest_seconds=REST, seed=rng, realism=Realism())
    assert _hashes(p) == _expected(case)
    assert Realism().is_default()


def test_fixes_leave_trial_order_and_gains_untouched():
    d = _old_dials("custom_int_seed")
    on = Realism(depth_cv=0.5, onset_sd=0.3, ipsi_frac=0.5, common_psd=([1.0, 40.0], [1.0, 1.0]), filter="mne")
    p = simulate_person(d, toy_head(), n_trials=N, rest_seconds=REST, seed=11, realism=on)
    h = _hashes(p)
    assert h["y"] == _expected("custom_int_seed")["y"] and h["gain"] == _expected("custom_int_seed")["gain"]
    assert h["X"] != _expected("custom_int_seed")["X"]


def test_mne_filter_matches_the_real_pipeline_filter():
    """White noise: sim's MNE path at 250 Hz vs the loader's steps (filter at 1000 Hz, resample to 250).
    Band-averaged power ratios must be the same in the pass band and at both edges (only the overall
    scale differs, because white noise of unit variance at 1000 Hz has a quarter of the density)."""
    rng = np.random.default_rng(0)
    raw = mne.io.RawArray(rng.standard_normal((4, 1000 * 240)), mne.create_info(4, 1000.0, "eeg"), verbose="ERROR")
    raw.filter(0.5, 45.0, verbose="ERROR")
    raw.resample(250.0, verbose="ERROR")
    sim = mne.filter.filter_data(rng.standard_normal((4, 250 * 240)), 250.0, 0.5, 45.0, verbose="ERROR")
    f, pr = signal.welch(raw.get_data(), 250, nperseg=2500)
    _, ps = signal.welch(sim, 250, nperseg=2500)
    bands = [(0.2, 0.3), (0.4, 0.6), (1, 2), (5, 10), (20, 30), (40, 44), (44, 46), (48, 52)]
    ratio = [ps.mean(0)[(f >= lo) & (f <= hi)].mean() / pr.mean(0)[(f >= lo) & (f <= hi)].mean() for lo, hi in bands]
    assert np.all(np.abs(np.array(ratio) / np.median(ratio) - 1) < 0.12), ratio


def test_mne_filter_keeps_power_flat_to_45_hz_where_butterworth_bends():
    d = replace(Dials(), mu_uv=0.0, sensor_uv=0.0, gain_sd=0.0, noise_slope=0.0, bg_psd10=1.0)
    for filt, lo, hi in (("butter", -0.35, -0.1), ("mne", -0.03, 0.03)):
        p = simulate_person(d, toy_head(), seed=1, realism=Realism(filter=filt))
        f, psd = signal.welch(p["rest"], 250, nperseg=1000)
        psd = psd.mean(0)
        dev = np.log10(psd[(f >= 38) & (f <= 42)].mean() / psd[(f >= 15) & (f <= 25)].mean())
        assert lo < dev < hi, (filt, dev)


def test_common_signal_is_identical_on_every_electrode():
    d = replace(QUIET, mu_uv=0.0)
    p = simulate_person(d, toy_head(), seed=2, realism=Realism(common_psd=([1.0, 40.0], [2.0, 2.0])))
    X = p["rest"]
    assert np.allclose(X, X[0:1], atol=1e-4)                 # no other signal: all channels the same
    f, psd = signal.welch(X[0], 250, nperseg=1000)
    assert 1.6 < psd[(f >= 5) & (f <= 30)].mean() < 2.4


def _late_power(p, ch, cls):
    return (p["X"][p["y"] == cls, ch, 250:] ** 2).mean(axis=-1)       # 1.5-3.5 s after the cue


def test_ipsilateral_drop_has_the_set_fraction():
    base = replace(QUIET, erd_depth=0.6, erd_onset=0.3, erd_ramp=0.2)
    p0 = simulate_person(base, toy_head(), seed=5)
    p1 = simulate_person(base, toy_head(), seed=5, realism=Realism(ipsi_frac=0.5))
    # C3 in left-hand trials is ipsilateral: power falls to 1 - 0.5 * 0.6 = 0.7 of the no-fix value
    assert abs(_late_power(p1, C3, 0).mean() / _late_power(p0, C3, 0).mean() - 0.7) < 0.08
    assert abs(_late_power(p1, C3, 1).mean() / _late_power(p0, C3, 1).mean() - 1.0) < 0.05   # contra unchanged


def test_depth_variation_spreads_trials_and_onset_jitter_smears_the_average():
    base = replace(QUIET, erd_depth=0.5, erd_onset=1.0, erd_ramp=0.2)
    p0 = simulate_person(base, toy_head(), seed=6)
    p1 = simulate_person(base, toy_head(), seed=6, realism=Realism(depth_cv=0.6))
    v = lambda p: np.log(_late_power(p, C3, 1)).std()
    assert v(p1) > 1.1 * v(p0)
    assert abs(_late_power(p1, C3, 1).mean() / _late_power(p0, C3, 1).mean() - 1) < 0.15   # mean depth about kept
    p2 = simulate_person(base, toy_head(), seed=6, realism=Realism(onset_sd=0.5))
    early = lambda p: (p["X"][p["y"] == 1, C3, 50:125] ** 2).mean()     # 0.7-1.0 s: just before the set onset
    assert early(p2) < early(p0)                                          # some trials have dropped already


def test_unit_gain_common_signal_is_identical_on_every_electrode_despite_gain_spread():
    d = replace(QUIET, mu_uv=0.0, gain_sd=0.3)
    psd = ([1.0, 40.0], [2.0, 2.0])
    p = simulate_person(d, toy_head(), seed=2, realism=Realism(common_psd=psd, common_unit_gain=True))
    assert np.allclose(p["rest"], p["rest"][0:1], atol=1e-4)            # gains do not touch it
    q = simulate_person(d, toy_head(), seed=2, realism=Realism(common_psd=psd))
    assert not np.allclose(q["rest"], q["rest"][0:1], atol=1e-2)        # B2: scaled by each gain
    assert not Realism(common_unit_gain=True).is_default()
