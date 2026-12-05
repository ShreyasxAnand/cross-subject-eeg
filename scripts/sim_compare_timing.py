"""B5a test: early share of the 8-13 Hz information, fake (baseline vs variant) against real.

T = |early_share_fake - early_share_real|; paired bootstrap (fake people resampled jointly for the
baseline and the variant, real people independently), 2000 resamples. Early share as in A3:
info(early) / (info(early) + info(late)), info = within - across, 'real' normalisation.

    python -m scripts.sim_compare_timing --base A3_fake_where --variant B5a_timing --out B5a_onset
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sim_compare_profiles import ROOT, wide


def early(w: pd.DataFrame) -> float:
    m = w.mean()
    e = m["8-13|within|early"] - m["8-13|across|early"]
    l = m["8-13|within|late"] - m["8-13|across|late"]
    return float(e / (e + l))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    real = wide(["A2_real_where"], "real")
    fb, fv = wide([args.base], "real"), wide([args.variant], "real")
    assert list(fb.index) == list(fv.index)
    # low-eye third of real people: per-person |(F9 - F10)/2| window-mean class difference
    from scripts.eye_slow_difference import person
    from eegproj.folds import ALL_SUBJECTS
    h = pd.Series({s: abs((lambda d: (d["F9"] - d["F10"]) / 2)(person(s)[0])) for s in ALL_SUBJECTS})
    low = real.loc[h[h <= h.quantile(1 / 3)].index]
    rng = np.random.default_rng(0)
    res = {}
    for label, ref in (("all_real", real), ("low_eye_third", low)):
        er, eb, ev = early(ref), early(fb), early(fv)
        t0, t1 = abs(eb - er), abs(ev - er)
        d = []
        for _ in range(2000):
            ri = rng.choice(len(ref), len(ref))
            fi = rng.choice(len(fb), len(fb))
            r_ = early(ref.iloc[ri])
            d.append(abs(early(fv.iloc[fi]) - r_) - abs(early(fb.iloc[fi]) - r_))
        lo, hi = np.percentile(d, [2.5, 97.5])
        res[label] = {"early_real": er, "early_base": eb, "early_variant": ev, "T_base": t0, "T_variant": t1,
                      "change_ci": [float(lo), float(hi)], "improved": bool(t1 <= 0.75 * t0 and hi < 0)}
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "timing_compare.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
