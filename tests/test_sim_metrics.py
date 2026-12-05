"""Realism measurements recover known settings on simulated people (toy head, no real data)."""
from dataclasses import replace

import numpy as np

from eegproj.data import PreprocConfig
from eegproj.sim import Dials, simulate_person
from scripts.sim_metrics import common_share, drop_measures
from tests.test_sim import QUIET, toy_head

LONG = PreprocConfig(tmin=-1.5, tmax=3.5)


def test_drop_measures_recover_depth_side_and_onset():
    d = replace(QUIET, erd_depth=0.6, erd_onset=1.0, erd_ramp=0.3)
    p = simulate_person(d, toy_head(), seed=3, cfg=LONG, rest_seconds=0.0)
    m = drop_measures(p["X"], p["y"])
    # toy head: Laplacian C3 = C3 minus neighbours that are silent, so it is the left patch itself
    assert abs(m["contra"] - 0.6) < 0.08 and abs(m["ipsi"]) < 0.08
    assert 0.6 < m["onset"] < 1.3
    assert 0.8 < m["sd_ratio"] < 1.25


def test_long_window_contains_the_network_window_exactly():
    a = simulate_person(Dials(), toy_head(), seed=4, rest_seconds=0.0)
    b = simulate_person(Dials(), toy_head(), seed=4, rest_seconds=0.0, cfg=LONG)
    assert np.array_equal(b["X"][:, :, 500:1250], a["X"])


def test_common_share_is_one_for_identical_channels_and_small_for_independent():
    rng = np.random.default_rng(0)
    same = np.repeat(rng.standard_normal((10, 1, 750)), 26, axis=1)
    assert common_share(same)["2-7"] > 0.99
    assert common_share(rng.standard_normal((10, 26, 750)))["8-13"] < 0.1


def test_onset_floor_keeps_the_drop_under_12_percent_at_the_cue():
    """Fake-training test: onset_fold_floor's floor, checked against sim.py's own ramp."""
    from scripts.sim_scorecard import onset_floor
    lo = onset_floor()
    assert lo == 0.25
    k = 4.0 / 0.5
    at_cue = lambda on: 1 / (1 + np.exp(k * on)) - 1 / (1 + np.exp(k * 4.0))
    assert at_cue(lo) < 0.12 <= at_cue(lo - 0.01)
