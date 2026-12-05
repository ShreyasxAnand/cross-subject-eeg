"""Side-by-side summary of Stage 2 realism runs (same fake people, different simulator settings).

    python -m scripts.sim_compare_realism old=results/realism_eegnet \
        beta_indep=results/realism_eegnet_beta_independent beta_linked=results/realism_eegnet_beta_linked \
        --out results/realism_beta_comparison.md

The first run is the reference for paired tests (same seeds, so person i is the same dial set
apart from the beta dials). Spearman p-values are not corrected for the number of dials.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DIALS = ["erd_depth", "mu_freq", "mu_uv", "gain_sd", "mu_bw", "bg_psd10", "erd_onset", "noise_slope",
         "beta_erd_depth", "beta_freq", "beta_uv", "amp_uv"]
BINS = [0, 0.5, 0.6, 0.7, 0.8, 1.01]
BIN_NAMES = ["<50", "50-60", "60-70", "70-80", "80+"]
REAL_RUN = "results/eegnet_dev/per_subject.csv"   # Stage 1 EEGNet, dev folds: the real-people reference


def table(rows: list[list], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="label=run_dir")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--out")
    args = ap.parse_args()
    runs = {r.split("=")[0]: pd.read_csv(Path(r.split("=")[1]) / "realism.csv") for r in args.runs}
    labels = list(runs)
    ref = runs[labels[0]]
    for k, df in runs.items():
        assert (df["person"].values == ref["person"].values).all(), k
        assert np.allclose(df["erd_depth"], ref["erd_depth"]) and np.allclose(df["mu_freq"], ref["mu_freq"]), k
    thr = 0.5 + 1.645 * 0.5 / np.sqrt(args.trials)
    md = [f"Chance threshold: {100 * thr:.1f}% (one-sided 5%, {args.trials} trials). "
          f"Paired tests against `{labels[0]}` (same 100 people)."]

    for how in ("real", "self"):
        col = f"acc_{how}"
        md.append(f"\n## Normalisation: {how}\n")
        rows = []
        for k, df in runs.items():
            a = df[col]
            row = [k, f"{100 * a.mean():.1f}", f"{100 * a.median():.1f}",
                   f"{100 * a.min():.1f}–{100 * a.max():.1f}", f"{int((a > thr).sum())}/{len(a)}"]
            if k == labels[0]:
                row += ["", ""]
            else:
                d = a - ref[col]
                row += [f"{100 * d.mean():+.1f} ({int((d > 0).sum())} up / {int((d < 0).sum())} down)",
                        f"{stats.wilcoxon(a, ref[col]).pvalue:.2g}"]
            rows.append(row)
        md.append(table(rows, ["run", "mean %", "median %", "range %", "above chance", "change vs ref (people)",
                               "Wilcoxon p"]))

        hist = [[k] + list(np.histogram(df[col], BINS)[0]) for k, df in runs.items()]
        if how == "real" and Path(REAL_RUN).exists():
            real = pd.read_csv(REAL_RUN).groupby("subject")["acc"].mean()
            hist.append([f"real people (n={len(real)}, mean {100 * real.mean():.1f}%)"]
                        + list(np.histogram(real, BINS)[0]))
        md.append("\nAccuracy histogram (number of people):\n")
        md.append(table(hist, ["run"] + BIN_NAMES))

        md.append("\nSpearman rank correlation of accuracy with each dial (p in brackets; blank = dial absent "
                  "or constant):\n")
        crow = []
        for dial in DIALS:
            r = [dial]
            for k, df in runs.items():
                if dial not in df or df[dial].nunique() < 2:
                    r.append("")
                    continue
                rho, p = stats.spearmanr(df[dial], df[col])
                r.append(f"{rho:+.2f} ({p:.2g})")
            crow.append(r)
        md.append(table(crow, ["dial"] + labels))

        nets = sorted(c[len(col) + 1:] for c in ref.columns if c.startswith(col + "_"))
        nrow = [[n] + [f"{100 * df[f'{col}_{n}'].mean():.1f}" for df in runs.values()] for n in nets]
        md.append("\nPer-network mean accuracy (%):\n")
        md.append(table(nrow, ["network"] + labels))

    text = "\n".join(md)
    print(text)
    if args.out:
        Path(args.out).write_text("# Stage 2 realism: old vs beta\n\n" + text + "\n")


if __name__ == "__main__":
    main()
