"""Dial measurement and dial-test bookkeeping, on a toy head model (no downloads)."""
from dataclasses import replace

import numpy as np
import pandas as pd

from eegproj.dialtest import SWEEP, summarise
from eegproj.measure import measure_person
from eegproj.sim import DIAL_RANGES, Dials, simulate_person
from tests.test_sim import toy_head


def test_measurements_recover_the_dials_we_set():
    # The toy head has uncorrelated background on every channel, which the Laplacian amplifies,
    # so the background is turned down here. The real head model is checked by `main.py reality`.
    quiet = replace(Dials(), gain_sd=0.0, bg_psd10=0.2)
    for dials in (replace(quiet, mu_freq=9.0, noise_slope=0.8, erd_depth=0.7, erd_onset=1.5),
                  replace(quiet, mu_freq=12.0, noise_slope=1.7, erd_depth=0.4, erd_onset=0.8)):
        m = measure_person(simulate_person(dials, toy_head(), seed=0))
        assert abs(m["mu_freq"] - dials.mu_freq) < 0.8
        assert abs(m["noise_slope"] - dials.noise_slope) < 0.3
        assert abs(m["erd_depth"] - dials.erd_depth) < 0.2
        assert abs(m["erd_onset"] - dials.erd_onset) < 0.5


def test_no_drop_measures_as_no_drop():
    m = measure_person(simulate_person(replace(Dials(), erd_depth=0.0), toy_head(), seed=1))
    assert m["erd_depth"] < 0.1 and np.isnan(m["erd_onset"])


def test_sweep_values_stay_inside_the_sampling_ranges():
    for dial, values in SWEEP.items():
        lo, hi, _ = DIAL_RANGES[dial]
        assert lo <= min(values) and max(values) <= hi


def test_summary_ranks_dials_by_fall():
    df = pd.DataFrame(
        [{"dial": "mu_freq", "value": v, "repeat": r, "acc": a} for v, a in ((8, 0.5), (13, 0.8)) for r in range(2)]
        + [{"dial": "gain_sd", "value": v, "repeat": r, "acc": a} for v, a in ((0, 0.7), (0.3, 0.65)) for r in range(2)])
    s = summarise(df)
    assert list(s["dial"]) == ["mu_freq", "gain_sd"]
    assert abs(s.loc[0, "fall"] - 0.3) < 1e-9 and s.loc[0, "worst_value"] == 8
