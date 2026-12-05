"""Arms table and pre-registered comparisons for the Adapt v2 run. Every accuracy is on trials 21-200 of the test person's session 2.

    python -m scripts.adapt_v2_compare --phase 1    # A, B (rescored), arm 1 (ea_rest), arm 2 (ea_first20) + build rule
    python -m scripts.adapt_v2_compare --phase 2    # all arms and comparisons -> results/adapt_v2/compare/

Rule (as in scripts/adapt_v1_compare.compare): per-person accuracy averaged over the 3 seeds, paired over the
54 test people, mean difference in points, 95% bootstrap over people (10,000 resamples, fresh numpy seed 0 per
comparison). Better: mean >= +1 and interval > 0; worse: mean <= -1 and interval < 0; else no detectable difference.
Fold as the unit (secondary): t interval, folds favouring, exact Wilcoxon. Descriptive extra (not part of the rule):
a hierarchical bootstrap resampling, within each fold, the 3 seeds and the 9 people (10,000 draws, seed 1).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.adapt_v1_compare import compare

NEW = Path("results/jobs/adapt_v2")
RESC = Path("results/adapt_v2/rescored")
OUT = Path("results/adapt_v2/compare")
SEEDS = (0, 1, 2)
FOLDS = [f"dev{k}" for k in range(6)]
LABELS = {"A": (RESC, "real"), "B": (RESC, "ea"), "R1": (NEW, "ea_rest"), "R2": (NEW, "ea_first20"),
          "V2": (NEW, "adapt2"), "V2c": (NEW, "adapt2_const")}
PHASE_LABELS = {1: ["A", "B", "R1", "R2"], 2: ["A", "B", "R1", "R2", "V2", "V2c", "V2swap"]}
PHASE_COMPS = {1: [("R1", "R2"), ("R1", "A"), ("R1", "B"), ("R2", "A"), ("R2", "B")],
               2: [("R1", "R2"), ("R1", "A"), ("R1", "B"), ("R2", "A"), ("R2", "B"),
                   ("V2", "R2"), ("V2", "A"), ("V2", "V2c"), ("V2", "V2swap")]}


def load(labels: list[str]) -> pd.DataFrame:
    rows = []
    for lab in labels:
        if lab == "V2swap":
            continue
        root, arm = LABELS[lab]
        for f in FOLDS:
            for s in SEEDS:
                d = root / arm / f"{f}_seed{s}"
                if root is NEW and not (d / "result.json").exists():
                    raise SystemExit(f"missing finished job {d}")
                ps = pd.read_csv(d / "per_subject.csv")
                assert (ps.n_trials == 180).all(), f"{d}: not scored on trials 21-200"
                rows.append(ps.assign(label=lab))
                if lab == "V2" and "V2swap" in labels:
                    rows.append(pd.read_csv(d / "per_subject_swapped.csv").assign(label="V2swap"))
    return pd.concat(rows, ignore_index=True)


def person_table(df):
    t = df.groupby(["subject", "label"])["acc"].mean().unstack("label")
    t["fold"] = df.groupby("subject")["fold"].first()
    return t


def hierarchical(df, a, b, n=10_000, seed=1):
    """Resample, within each fold, the 3 seeds and the 9 people; mean of per-person seed-mean differences."""
    rng = np.random.default_rng(seed)
    piv = {lab: df[df.label == lab].pivot_table(index="subject", columns="seed", values="acc") for lab in (a, b)}
    d = (piv[a] - piv[b]) * 100                                         # (subject, seed)
    fold = df.groupby("subject")["fold"].first()
    blocks = [d.loc[fold[fold == f].index].values for f in FOLDS]
    out = np.empty(n)
    for i in range(n):
        vals = []
        for blk in blocks:
            ppl = blk[rng.integers(0, blk.shape[0], blk.shape[0])]
            vals.append(ppl[:, rng.integers(0, blk.shape[1], blk.shape[1])].mean(axis=1))
        out[i] = np.concatenate(vals).mean()
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def arms_table(df, t, labels):
    rows = []
    for lab in labels:
        g = df[df.label == lab]
        per_seed = g.groupby("seed")["acc"].mean() * 100
        fs = g.groupby(["fold", "seed"])["acc"].mean().unstack("seed") * 100
        r = {"arm": lab, "mean": float(t[lab].mean() * 100), "median": float(t[lab].median() * 100),
             "sd_people": float(t[lab].std() * 100), "below_70": int((t[lab] < 0.70).sum()),
             **{f"seed{s}": float(per_seed[s]) for s in SEEDS}, "seed_sd": float(per_seed.std(ddof=1))}
        for f in FOLDS:
            r[f] = float(fs.loc[f].mean())
            r[f"{f}_seed_range"] = float(fs.loc[f].max() - fs.loc[f].min())
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, choices=[1, 2], required=True)
    phase = ap.parse_args().phase
    out = OUT / f"phase{phase}"
    out.mkdir(parents=True, exist_ok=True)
    labels = PHASE_LABELS[phase]
    df = load(labels)
    df.to_csv(out / "per_subject_all.csv", index=False)
    t = person_table(df)
    assert len(t) == 54 and t[labels].notna().all().all()
    t.to_csv(out / "per_person_seedmean.csv")
    at = arms_table(df, t, labels)
    at.to_csv(out / "arms_table.csv", index=False)
    comps = []
    for a, b in PHASE_COMPS[phase]:
        c = compare(t, a, b)                                           # fresh rng(0) per comparison, ties rounded
        c["hier_ci"] = hierarchical(df, a, b)
        comps.append(c)
    pd.DataFrame(comps).to_csv(out / "comparisons.csv", index=False)
    rule = next(c for c in comps if c["comparison"] == "R1 vs R2")
    build_on = "rest" if rule["verdict"] == "better" else "first20"
    res = {"arms": at.to_dict("records"), "comparisons": comps,
           "adapt2_reference_by_rule": build_on, "rule_R1_vs_R2": rule["verdict"]}
    if phase == 2:
        decided = json.loads((OUT / "phase1" / "report.json").read_text())["adapt2_reference_by_rule"]
        runs = []
        for lab in ("R1", "R2", "V2", "V2c"):
            root, arm = LABELS[lab]
            for f in FOLDS:
                for s in SEEDS:
                    r = json.loads((root / arm / f"{f}_seed{s}" / "result.json").read_text())
                    runs.append({"arm": lab, "fold": f, "seed": s, "epochs": r["epochs_run"],
                                 "best_epoch": r["best"]["epoch"], "val_acc": r["best"]["val_acc"],
                                 "fit_s": r["fit_s"], "ref": r["ref"], "params": r["parameters"]["total"]})
        rd = pd.DataFrame(runs)
        bad = rd[rd.arm.isin(["V2", "V2c"]) & (rd.ref != decided)]
        if len(bad):
            raise SystemExit(f"{len(bad)} Adapt v2 jobs used a reference other than the rule's ({decided})")
        rd.to_csv(out / "runs.csv", index=False)
        res["training"] = rd.groupby("arm")[["epochs", "best_epoch", "fit_s"]].mean().to_dict("index")
        res["parameters"] = json.loads((NEW / "adapt2" / "dev0_seed0" / "result.json").read_text())["parameters"]
        ex = t.assign(V2_minus_A=(t.V2 - t.A) * 100, V2_minus_R2=(t.V2 - t.R2) * 100,
                      V2_minus_V2c=(t.V2 - t.V2c) * 100).sort_values("V2_minus_R2")
        ex.to_csv(out / "exploratory_gain.csv")
    (out / "report.json").write_text(json.dumps(res, indent=1))
    pd.set_option("display.width", 250)
    print(at[["arm", "mean", "median", "sd_people", "below_70", "seed0", "seed1", "seed2", "seed_sd"] + FOLDS]
          .round(2).to_string(index=False))
    print()
    cols = ["comparison", "mean_diff_pts", "ci_lo", "ci_hi", "verdict", "people_higher", "people_lower",
            "people_equal", "fold_mean_diff_pts", "fold_t_ci_lo", "fold_t_ci_hi", "folds_favouring",
            "fold_wilcoxon_p", "hier_ci"]
    print(pd.DataFrame(comps)[cols].round(3).to_string(index=False))
    print(f"\nrule R1 vs R2: {rule['verdict']} -> Adapt v2 reference: {build_on}")
    if phase == 2:
        print(rd.groupby("arm")[["epochs", "best_epoch", "fit_s"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
