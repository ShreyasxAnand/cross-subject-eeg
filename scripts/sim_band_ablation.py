"""Pre-registered real-data band test: do the frozen Stage 1 EEGNets use beta on real people?

Each dev-fold network scores its own test people (session 2, that fold's training scaler), as in
Stage 1, after one frequency band of every trial has been removed, kept alone, or shuffled
between trials of the same person. Conditions and decision rule are fixed before this was run.
Real data only; nothing is trained or tuned.

    python -m scripts.sim_band_ablation        # -> results/real_band_ablation/
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from eegproj.data import PreprocConfig, load_subjects
from eegproj.fake_eval import load_frozen, predict_array
from eegproj.train import get_device

OUT = Path("results/real_band_ablation")
BETA, MU = (15.0, 30.0), (8.0, 13.0)
EDGE = 1.0          # Hz, width of the raised-cosine edge centred on each band limit
N_PERM = 5
MIN_DROP, ALPHA, MIN_CONTROL_DROP = 0.02, 0.05, 0.10


def band_mask(n_times: int, sfreq: float, lo: float, hi: float) -> np.ndarray:
    """Weights in [0, 1] on the rfft bins: 1 inside [lo, hi], smooth 1 Hz edges, 0 outside."""
    f = np.fft.rfftfreq(n_times, 1.0 / sfreq)
    def ramp(x):            # 0 below -EDGE/2, 1 above +EDGE/2
        return np.clip(0.5 - 0.5 * np.cos(np.pi * np.clip((x + EDGE / 2) / EDGE, 0, 1)), 0, 1)
    return ramp(f - lo) * ramp(hi - f)


def split(X: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """X (..., n_times) -> (in-band part, the rest); they sum to X."""
    band = np.fft.irfft(np.fft.rfft(X, axis=-1) * mask, n=X.shape[-1], axis=-1)
    return band, X - band


def shuffled(X: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    band, rest = split(X, mask)
    return rest + band[rng.permutation(len(X))]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = get_device()
    frozen = load_frozen("results/eegnet_dev", device)
    pre = PreprocConfig(**frozen[0][3]["preproc"])
    n_times = int(round((pre.tmax - pre.tmin) * pre.sfreq))
    m_beta = band_mask(n_times, pre.sfreq, *BETA)
    m_mu = band_mask(n_times, pre.sfreq, *MU)
    m_low = band_mask(n_times, pre.sfreq, -10.0, BETA[0])      # keep < 15 Hz (lower edge far below 0)

    rows = []
    for name, model, scaler, meta in frozen:
        data = load_subjects(meta["test"], pre)
        for s in meta["test"]:
            X, y = data[s]["2"]["X"].astype(np.float64), data[s]["2"]["y"]
            acc = lambda Z: float((predict_array(model, scaler.transform(Z.astype(np.float32)), device) == y).mean())
            rng = np.random.default_rng(10_000 + s)
            row = {"network": name, "subject": s,
                   "A_none": acc(X),
                   "B_lowpass15": acc(split(X, m_low)[0]),
                   "C_beta_removed": acc(split(X, m_beta)[1]),
                   "D_beta_shuffled": float(np.mean([acc(shuffled(X, m_beta, rng)) for _ in range(N_PERM)])),
                   "E_beta_only": acc(split(X, m_beta)[0]),
                   "F_mu_shuffled": float(np.mean([acc(shuffled(X, m_mu, rng)) for _ in range(N_PERM)]))}
            rows.append(row)
            print(f"{name} s{s:02d} " + " ".join(f"{k[0]} {v:.3f}" for k, v in row.items()
                                                  if k not in ("network", "subject")), flush=True)
    df = pd.DataFrame(rows).sort_values("subject")
    df.to_csv(OUT / "per_subject.csv", index=False)

    stage1 = pd.read_csv("results/eegnet_dev/per_subject.csv").set_index("subject")["acc"]
    reproduced = bool(np.allclose(df.set_index("subject")["A_none"], stage1.loc[df.subject].values))
    conds = [c for c in df.columns if c[:2] in ("A_", "B_", "C_", "D_", "E_", "F_")]
    summary = {"reproduces_stage1": reproduced, "conditions": {}}
    for c in conds:
        d = df["A_none"] - df[c]
        p = float(stats.wilcoxon(df["A_none"], df[c]).pvalue) if c != "A_none" else None
        summary["conditions"][c] = {"mean": float(df[c].mean()), "median": float(df[c].median()),
                                    "drop_vs_A": float(d.mean()), "wilcoxon_p": p,
                                    "people_worse": int((d > 0).sum()), "people_better": int((d < 0).sum()),
                                    "per_network_mean": df.groupby("network")[c].mean().round(4).to_dict()}
    D, F = summary["conditions"]["D_beta_shuffled"], summary["conditions"]["F_mu_shuffled"]
    sensitive = F["drop_vs_A"] >= MIN_CONTROL_DROP
    uses_beta = D["drop_vs_A"] >= MIN_DROP and D["wilcoxon_p"] < ALPHA
    summary["verdict"] = ("inconclusive (positive control did not drop enough)" if not sensitive else
                          "networks use real beta" if uses_beta else "no meaningful use of real beta")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nStage 1 reproduced person by person: {reproduced}")
    for c, s in summary["conditions"].items():
        p = "" if s["wilcoxon_p"] is None else f"  drop {100 * s['drop_vs_A']:+5.1f} pts  p={s['wilcoxon_p']:.2g}  " \
                                               f"({s['people_worse']} worse / {s['people_better']} better)"
        print(f"  {c:16s} mean {100 * s['mean']:5.1f}%  median {100 * s['median']:5.1f}%{p}")
    print(f"verdict: {summary['verdict']}\n-> {OUT}/per_subject.csv, summary.json")


if __name__ == "__main__":
    main()
