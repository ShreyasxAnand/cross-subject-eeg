"""Decision rule of scripts/adapt_v1_compare.py on synthetic per-person accuracies."""
import numpy as np
import pandas as pd

from scripts.adapt_v1_compare import compare


def _table(shift, noise, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.55, 0.9, 54)
    t = pd.DataFrame({"A": base, "D": base + shift + noise * rng.standard_normal(54)},
                     index=pd.Index(range(1, 55), name="subject"))
    t["fold"] = [f"dev{i % 6}" for i in range(54)]
    return t


def test_better_worse_and_no_difference():
    rng = np.random.default_rng(0)
    assert compare(_table(0.03, 0.01), "D", "A", rng)["verdict"] == "better"
    assert compare(_table(-0.03, 0.01), "D", "A", rng)["verdict"] == "worse"
    assert compare(_table(0.0, 0.02), "D", "A", rng)["verdict"] == "no detectable difference"
    # Interval excludes 0 but the mean is below the 1-point bar: no detectable difference.
    r = compare(_table(0.005, 0.001), "D", "A", rng)
    assert r["ci_lo"] > 0 and r["verdict"] == "no detectable difference"
    assert len(r["fold_diffs_pts"]) == 6 and 0 <= r["fold_wilcoxon_p"] <= 1
