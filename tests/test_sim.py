"""Simulator checks on a toy head model (no fsaverage download needed)."""
from dataclasses import replace

import numpy as np
from scipy import signal

from eegproj.channels import CHANNELS
from eegproj.sim import DIAL_RANGES, Dials, HeadModel, sample_dials, simulate_person

C3, C4 = CHANNELS.index("C3"), CHANNELS.index("C4")


def toy_head() -> HeadModel:
    """Left patch seen only at C3, right patch only at C4, uncorrelated background."""
    left, right = np.zeros(len(CHANNELS)), np.zeros(len(CHANNELS))
    left[C3], right[C4] = 1.0, 1.0
    return HeadModel(list(CHANNELS), left, right, np.eye(len(CHANNELS)))


QUIET = replace(Dials(), bg_psd10=0.0, sensor_uv=0.0, gain_sd=0.0)   # mu rhythm only


def test_output_matches_real_data_format():
    p = simulate_person(Dials(), toy_head(), seed=0)
    assert p["X"].shape == (200, 26, 750) and p["X"].dtype == np.float32
    assert p["rest"].shape == (26, 15000)
    assert np.bincount(p["y"]).tolist() == [100, 100]
    again = simulate_person(Dials(), toy_head(), seed=0)
    assert np.array_equal(p["X"], again["X"]) and np.array_equal(p["y"], again["y"])
    assert not np.array_equal(p["X"], simulate_person(Dials(), toy_head(), seed=1)["X"])


def test_background_follows_slope_and_level():
    for slope in (0.5, 2.0):
        d = replace(Dials(), mu_uv=0.0, sensor_uv=0.0, gain_sd=0.0, noise_slope=slope, bg_psd10=1.0)
        f, psd = signal.welch(simulate_person(d, toy_head(), seed=1)["rest"], 250, nperseg=1000)
        psd = psd.mean(axis=0)
        band = (f >= 2) & (f <= 40)
        fitted = -np.polyfit(np.log10(f[band]), np.log10(psd[band]), 1)[0]
        assert abs(fitted - slope) < 0.15
        assert 0.8 < psd[f == 10][0] < 1.25


def test_drop_is_opposite_the_imagined_hand_and_has_set_depth():
    p = simulate_person(replace(QUIET, erd_depth=0.6, erd_onset=0.3, erd_ramp=0.2), toy_head(), seed=2)
    late = (p["X"][:, :, 250:] ** 2).mean(axis=-1)          # 1.5–3.5 s after the cue, drop complete
    left, right = p["y"] == 0, p["y"] == 1
    # Right hand (y = 1) lowers the left hemisphere (C3); left hand lowers the right (C4).
    assert abs(late[right, C3].mean() / late[left, C3].mean() - 0.4) < 0.08
    assert abs(late[left, C4].mean() / late[right, C4].mean() - 0.4) < 0.08


def test_onset_moves_the_drop_in_time():
    def c3_power(onset):
        p = simulate_person(replace(QUIET, erd_depth=0.8, erd_onset=onset, erd_ramp=0.2), toy_head(), seed=3)
        sq = p["X"][p["y"] == 1, C3] ** 2
        return sq[:, :100].mean(), sq[:, 500:].mean()        # 0.5–0.9 s and 2.5–3.5 s after the cue
    early_a, late_a = c3_power(0.3)    # already dropped when the window opens
    early_b, late_b = c3_power(1.5)    # still at rest level early on
    assert early_b > 3 * early_a
    assert abs(late_a / late_b - 1) < 0.25


def test_resting_segment_has_no_drop_and_mu_at_set_frequency():
    for freq in (8.5, 12.5):
        p = simulate_person(replace(QUIET, mu_freq=freq, mu_uv=3.0), toy_head(), seed=4)
        f, psd = signal.welch(p["rest"][C3], 250, nperseg=2000)
        centre = (f * psd).sum() / psd.sum()
        assert abs(centre - freq) < 0.3
        assert abs(p["rest"][C3].std() - 3.0) < 0.3


def test_gain_and_sampled_dials_stay_in_range():
    p = simulate_person(replace(Dials(), gain_sd=0.3), toy_head(), seed=5)
    assert 0.15 < np.log(p["gain"]).std() < 0.45
    rng = np.random.default_rng(0)
    for _ in range(50):
        d = sample_dials(rng)
        for name, (lo, hi, _) in DIAL_RANGES.items():
            assert lo <= getattr(d, name) <= hi
    only = sample_dials(rng, only=["mu_freq"])
    assert only.erd_depth == Dials().erd_depth and only.mu_freq != Dials().mu_freq
