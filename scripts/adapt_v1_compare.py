"""Arms table and pre-registered comparisons for the Adapt batch.

    python -m scripts.adapt_v1_compare            # reads results/jobs/adapt, writes results/adapt/compare/

Per person: accuracy averaged over the 3 seeds. Each comparison D vs X: paired over the 54 test people, mean
difference in points, 95% bootstrap interval (10,000 resamples of people, percentile, numpy seed 0).
Better: mean >= +1 and interval > 0; worse: mean <= -1 and interval < 0; else no detectable difference.
Fold as the unit (secondary): 6 per-fold differences, mean, 95% t interval, folds favouring D, exact Wilcoxon p.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

JOBS = Path("results/jobs/adapt")
OUT = Path("results/adapt/compare")
ARMS = {"A": "real", "B": "ea", "B2": "reststd", "C": "adapt_off", "D": "adapt"}
SEEDS = (0, 1, 2)
FOLDS = [f"dev{k}" for k in range(6)]
N_BOOT = 10_000


def load(expect_complete: bool = True) -> pd.DataFrame:
    rows = []
    for label, arm in ARMS.items():
        for f in FOLDS:
            for s in SEEDS:
                d = JOBS / arm / f"{f}_seed{s}"
                if not (d / "result.json").exists():
                    if expect_complete:
                        raise SystemExit(f"missing {d}")
                    continue
                ps = pd.read_csv(d / "per_subject.csv").assign(label=label)
                rows.append(ps)
                if arm == "adapt":
                    sw = pd.read_csv(d / "per_subject_swapped.csv").assign(label="Dswap")
                    rows.append(sw)
    return pd.concat(rows, ignore_index=True)


def person_table(df: pd.DataFrame) -> pd.DataFrame:
    """subject x label, accuracy averaged over seeds; plus the fold of each subject."""
    t = df.groupby(["subject", "label"])["acc"].mean().unstack("label")
    t["fold"] = df.groupby("subject")["fold"].first()
    return t


def compare(t: pd.DataFrame, a: str, b: str, rng=None) -> dict:
    """rng None: a fresh numpy generator with seed 0 for this comparison (the pre-registered "numpy seed 0").
    Differences are rounded to 1e-9 points before counting people higher / lower / equal (float ties)."""
    rng = np.random.default_rng(0) if rng is None else rng
    d = np.round((t[a] - t[b]).values * 100, 9)
    n = len(d)
    boot = np.array([d[rng.integers(0, n, n)].mean() for _ in range(N_BOOT)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    m = float(d.mean())
    verdict = ("better" if (m >= 1.0 and lo > 0) else "worse" if (m <= -1.0 and hi < 0)
               else "no detectable difference")
    fd = (t.groupby("fold")[a].mean() - t.groupby("fold")[b].mean()).values * 100
    tcrit = stats.t.ppf(0.975, len(fd) - 1)
    se = fd.std(ddof=1) / np.sqrt(len(fd))
    w = stats.wilcoxon(fd, method="exact") if np.any(fd != 0) else None
    return {"comparison": f"{a} vs {b}", "n_people": n, "mean_diff_pts": m, "median_diff_pts": float(np.median(d)),
            "ci_lo": float(lo), "ci_hi": float(hi), "verdict": verdict,
            "people_higher": int((d > 0).sum()), "people_lower": int((d < 0).sum()), "people_equal": int((d == 0).sum()),
            "fold_mean_diff_pts": float(fd.mean()), "fold_t_ci_lo": float(fd.mean() - tcrit * se),
            "fold_t_ci_hi": float(fd.mean() + tcrit * se), "folds_favouring": int((fd > 0).sum()),
            "fold_wilcoxon_p": float(w.pvalue) if w else 1.0, "fold_diffs_pts": [float(x) for x in fd]}


def arms_table(df: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lab in list(ARMS) + ["Dswap"]:
        g = df[df.label == lab]
        per_seed = g.groupby("seed")["acc"].mean() * 100                 # mean over the 54 people, each seed
        fold_seed = g.groupby(["fold", "seed"])["acc"].mean().unstack("seed") * 100
        r = {"arm": lab, "mean": float(t[lab].mean() * 100), "median": float(t[lab].median() * 100),
             "sd_people": float(t[lab].std() * 100), "below_70": int((t[lab] < 0.70).sum()),
             **{f"seed{s}": float(per_seed.get(s, np.nan)) for s in SEEDS},
             "seed_sd": float(per_seed.std(ddof=1)), "seed_range": float(per_seed.max() - per_seed.min())}
        for f in FOLDS:
            r[f] = float(fold_seed.loc[f].mean())
            r[f"{f}_seed_range"] = float(fold_seed.loc[f].max() - fold_seed.loc[f].min())
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    df.to_csv(OUT / "per_subject_all.csv", index=False)
    t = person_table(df)
    assert len(t) == 54 and t[list(ARMS) + ["Dswap"]].notna().all().all()
    t.to_csv(OUT / "per_person_seedmean.csv")
    at = arms_table(df, t)
    at.to_csv(OUT / "arms_table.csv", index=False)
    comps = [compare(t, "D", b) for b in ("A", "B", "B2", "C", "Dswap")]       # each re-seeded at 0
    pd.DataFrame(comps).to_csv(OUT / "comparisons.csv", index=False)
    # Exploratory: who gained or lost most with D over A (and over C).
    ex = t.assign(D_minus_A=(t.D - t.A) * 100, D_minus_C=(t.D - t.C) * 100,
                  D_minus_Dswap=(t.D - t.Dswap) * 100).sort_values("D_minus_A")
    ex.to_csv(OUT / "exploratory_gain.csv")
    # Training details per arm: epochs, best epoch, fit time, parameters.
    res = []
    for lab, arm in ARMS.items():
        for f in FOLDS:
            for s in SEEDS:
                r = json.loads((JOBS / arm / f"{f}_seed{s}" / "result.json").read_text())
                res.append({"arm": lab, "fold": f, "seed": s, "epochs": r["epochs_run"], "best_epoch": r["best"]["epoch"],
                            "val_acc": r["best"]["val_acc"], "test_acc": r["test_acc"], "fit_s": r["fit_s"],
                            "params": r.get("parameters", {}).get("total")})
    rd = pd.DataFrame(res)
    # C vs A bitwise, per (fold, seed): if every pair is identical, D vs C and D vs A are one comparison.
    same = []
    for f in FOLDS:
        for s in SEEDS:
            ha = json.loads((JOBS / "real" / f"{f}_seed{s}" / "history.json").read_text())
            hc = json.loads((JOBS / "adapt_off" / f"{f}_seed{s}" / "history.json").read_text())
            pa = pd.read_csv(JOBS / "real" / f"{f}_seed{s}" / "per_subject.csv")
            pc = pd.read_csv(JOBS / "adapt_off" / f"{f}_seed{s}" / "per_subject.csv")
            same.append({"fold": f, "seed": s, "history_identical": ha == hc,
                         "per_subject_identical": bool((pa.acc.values == pc.acc.values).all())})
    same = pd.DataFrame(same)
    same.to_csv(OUT / "c_vs_a_identity.csv", index=False)
    print(f"C vs A bitwise: history identical in {int(same.history_identical.sum())} of {len(same)} (fold, seed) pairs, "
          f"per-person accuracies identical in {int(same.per_subject_identical.sum())}")
    rd.to_csv(OUT / "runs.csv", index=False)
    params = {lab: json.loads((JOBS / arm / "dev0_seed0" / "result.json").read_text()).get("parameters")
              for lab, arm in ARMS.items()}
    (OUT / "report.json").write_text(json.dumps({"arms": at.to_dict("records"), "comparisons": comps,
                                                 "parameters": params,
                                                 "training": rd.groupby("arm")[["epochs", "best_epoch", "fit_s"]]
                                                 .mean().to_dict("index")}, indent=1))
    pd.set_option("display.width", 250)
    print(at[["arm", "mean", "median", "sd_people", "below_70", "seed0", "seed1", "seed2", "seed_sd"] + FOLDS]
          .round(2).to_string(index=False))
    print()
    print(pd.DataFrame(comps).drop(columns=["fold_diffs_pts"]).round(3).to_string(index=False))
    print("\nparameters:", params)
    print(rd.groupby("arm")[["epochs", "best_epoch", "fit_s"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
