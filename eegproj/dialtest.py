"""Stage 3: the dial test.

Change one dial at a time in fake people, keep every other dial at its typical
value, and record how well frozen networks trained on real people decode them.
Nothing is trained here.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .fake_eval import score_person
from .measure import MEASURED, measure_person
from .sim import MAIN_DIALS, Dials, HeadModel, sample_dials, simulate_person

# Values each dial is swept over (inside DIAL_RANGES).
SWEEP: dict[str, list[float]] = {
    "mu_freq": [8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0],
    "erd_depth": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    "erd_onset": [0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0],
    "noise_slope": [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0],
    "gain_sd": [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
    # Not among the guide's five dials; available with --dials for context.
    "mu_uv": [1.5, 2.0, 3.0, 4.5, 6.0],
    "bg_psd10": [0.5, 0.7, 1.0, 1.4, 2.0],
}

LABELS = {
    "mu_freq": "Rhythm speed (Hz)",
    "erd_depth": "Drop depth (fraction of power lost)",
    "erd_onset": "Drop onset (s after cue)",
    "noise_slope": "Noise slope (exponent)",
    "gain_sd": "Electrode gain spread (sd of log gain)",
    "mu_uv": "Rhythm strength (µV)",
    "bg_psd10": "Background level (µV²/Hz at 10 Hz)",
}


def sweep(frozen, head: HeadModel, pre, device, dials: list[str] = MAIN_DIALS, repeats: int = 10,
          trials: int = 200, seed: int = 0, base: Dials = Dials(), progress=None) -> pd.DataFrame:
    """One row per (dial, value, repeat). Repeat r uses the same random seed at every
    value, so points along a curve differ only in the dial."""
    rows = []
    for dial in dials:
        for value in SWEEP[dial]:
            for r in range(repeats):
                person = simulate_person(replace(base, **{dial: value}), head, n_trials=trials,
                                         rest_seconds=0.0, seed=seed + r, cfg=pre)
                accs = score_person(person, frozen, device, "real")
                rows.append({"dial": dial, "value": value, "repeat": r,
                             "acc": float(np.mean(list(accs.values()))),
                             **{f"acc_{k}": v for k, v in accs.items()}})
            if progress:
                progress(dial, value, np.mean([x["acc"] for x in rows[-repeats:]]))
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, base: Dials = Dials()) -> pd.DataFrame:
    """Per dial: accuracy at the best and worst setting and the fall between them, largest fall first."""
    out = []
    for dial, g in df.groupby("dial", sort=False):
        curve = g.groupby("value")["acc"].mean()
        out.append({"dial": dial, "typical": getattr(base, dial),
                    "best_value": curve.idxmax(), "best_acc": curve.max(),
                    "worst_value": curve.idxmin(), "worst_acc": curve.min(),
                    "fall": curve.max() - curve.min()})
    return pd.DataFrame(out).sort_values("fall", ascending=False).reset_index(drop=True)


def measure_real(data: dict, session: str, sfreq: float, tmin: float) -> pd.DataFrame:
    """Measured dials for each real person. `data` is the output of load_subjects."""
    return pd.DataFrame([{"subject": s, **measure_person(d[session], sfreq, tmin)} for s, d in data.items()])


def measure_fake(head: HeadModel, pre, n: int = 60, seed: int = 10_000) -> pd.DataFrame:
    """Fake people with all dials randomised: the value we set next to the value we measure back.
    Shows how far each measurement can be trusted on real people."""
    rows = []
    for i in range(n):
        rng = np.random.default_rng(seed + i)
        dials = sample_dials(rng)
        person = simulate_person(dials, head, seed=rng, cfg=pre)
        m = measure_person(person, pre.sfreq, pre.tmin)
        rows.append({"person": i, **{f"true_{k}": getattr(dials, k) for k in MEASURED},
                     **{f"meas_{k}": m[k] for k in MEASURED}})
    return pd.DataFrame(rows)
