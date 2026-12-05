"""Answer key for Adapt v2 (pre-registered). No training.
The gain-spread sweep of the earlier answer key (frozen simulator: B2u + B1, B2u fitted per fold; 10 fake people
per value, seeds 0-9, 200 trials + 60 s rest; gain_sd 0-0.3; other dials typical; drop depth 0.5 and 0.2), scored
by A (EEGNet), arm 2 (EEGNet + alignment from the first 20 trials) and Adapt v2, 18 networks each.
Every network scores trials 21-200 only. Arm 2 and Adapt v2 align with R^(-1/2) of the fake person's reference
(first 20 trials; Adapt v2 uses the reference its checkpoints record) and Adapt v2 reads the aligned, scaled
reference's features standardised with its stored training statistics.

    python -m scripts.adapt_v2_simulated sweep --depth 0.5 --l-freq 5.0
    python -m scripts.adapt_v2_simulated report
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.adapt_v1_simulated import DEPTHS, FOLDS, REPEATS, REST_S, SEED, SEEDS, TRIALS, falls, setup

NETS = {"A": Path("results/jobs/adapt/real"), "R2": Path("results/jobs/adapt_v2/ea_first20"),
        "V2": Path("results/jobs/adapt_v2/adapt2")}
OUT = Path("results/adapt_v2/answer_key")
N_BOOT = 2000
PAIRS = [("V2", "A"), ("R2", "A"), ("V2", "R2")]          # first = pre-registered primary comparison


def load_nets(device) -> dict:
    from eegproj.checkpoint import load_checkpoint
    nets = {}
    for lab, root in NETS.items():
        for f in FOLDS:
            for s in SEEDS:
                d = root / f"{f}_seed{s}"
                if not (d / "result.json").exists():
                    raise SystemExit(f"missing finished job {d}")
                nets.setdefault(lab, {}).setdefault(f, []).append((s, *load_checkpoint(d / "ckpt.pt", device)))
    return nets


def score(lab, model, scaler, meta, person, device, sfreq) -> float:
    import torch
    from eegproj.align import N_REF_TRIALS, align, reference_matrix
    from eegproj.ref_features import band_cross_spectra, log_power
    from eegproj.train import forward
    X, y = person["X"][N_REF_TRIALS:], person["y"][N_REF_TRIALS:]
    batch = {}
    if lab != "A":
        ref = person["rest"] if meta.get("ref") == "rest" else person["X"][:N_REF_TRIALS]
        W = reference_matrix(ref)
        X = align(X, W)
        if meta["model"] == "adapt2":
            r = align(ref, W)
            r = scaler.transform(r) if r.ndim == 3 else scaler.transform(r[None])[0]
            f = (log_power(band_cross_spectra(r, sfreq)) - np.asarray(meta["ref_mean"], np.float32)) \
                / np.asarray(meta["ref_std"], np.float32)
            batch["feats"] = torch.from_numpy(f.astype(np.float32)).to(device)[None].expand(len(X), -1, -1)
    batch["x"] = torch.from_numpy(scaler.transform(X)).to(device)
    with torch.no_grad():
        model.eval()
        pred = forward(model, batch).argmax(1).cpu().numpy()
    return float((pred == y).mean())


def run_sweep(depth: float, l_freq: float):
    from eegproj.dialtest import SWEEP
    from eegproj.sim import Dials, build_head_model, simulate_person
    from eegproj.train import get_device
    out = OUT / "parts" / f"gain_sd_depth{depth}.csv"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    device = get_device()
    pre, realism_for = setup(l_freq)
    head = build_head_model()
    nets = load_nets(device)
    rows, t0 = [], time.time()
    for value in SWEEP["gain_sd"]:
        dials = replace(Dials(), erd_depth=depth, gain_sd=value)
        for r in range(REPEATS):
            row = {"dial": "gain_sd", "depth": depth, "value": value, "repeat": r}
            for f in FOLDS:
                key, real, *ov = realism_for(r, f)
                assert not (ov and ov[0])
                person = simulate_person(dials, head, n_trials=TRIALS, rest_seconds=REST_S, seed=SEED + r, cfg=pre,
                                         realism=real)
                row[f"instance_{f}"] = key
                for lab in NETS:
                    for s, model, scaler, meta in nets[lab][f]:
                        row[f"acc_{lab}_{f}_s{s}"] = score(lab, model, scaler, meta, person, device, pre.sfreq)
            for lab in NETS:
                row[f"acc_{lab}"] = float(np.mean([row[f"acc_{lab}_{f}_s{s}"] for f in FOLDS for s in SEEDS]))
            rows.append(row)
        last = pd.DataFrame(rows[-REPEATS:])
        print(f"gain_sd = {value:<5g} depth {depth}: " + "  ".join(f"{lab} {last[f'acc_{lab}'].mean():.3f}"
                                                                    for lab in NETS) + f" ({time.time() - t0:.0f} s)",
              flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, curves = [], {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for i, depth in enumerate(DEPTHS):
        df = pd.read_csv(OUT / "parts" / f"gain_sd_depth{depth}.csv")
        piv = {lab: df.pivot(index="repeat", columns="value", values=f"acc_{lab}") for lab in NETS}
        curves[f"depth{depth}"] = {"value": piv["A"].columns.tolist(),
                                   **{lab: (100 * p.mean()).tolist() for lab, p in piv.items()}}
        for a, b in PAIRS:
            fall_b, fall_a = falls(piv[b], piv[a], piv[b].index.values)    # falls(x, y) returns (fall x, fall y)
            rng = np.random.default_rng(0)                             # fresh numpy seed 0 per comparison
            boot = np.array([falls(piv[b], piv[a], rng.choice(piv[b].index.values, len(piv[b])))
                             for _ in range(N_BOOT)])
            diff = boot[:, 1] - boot[:, 0]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            verdict = "smaller" if hi < 0 else ("larger" if lo > 0 else "no detectable difference")
            per_value = (100 * (piv[a] - piv[b]).mean()).round(2).tolist()
            rows.append({"depth": depth, "comparison": f"{a} vs {b}", "fall_first": 100 * fall_a,
                         "fall_second": 100 * fall_b, "fall_diff_pts": 100 * (fall_a - fall_b),
                         "ci_lo": 100 * lo, "ci_hi": 100 * hi,
                         "verdict_fall": verdict, "per_value_diff_pts": per_value})
        ax = axes[i]
        for lab, c in (("A", "C0"), ("R2", "C2"), ("V2", "C3")):
            m, se = piv[lab].mean(), piv[lab].std() / np.sqrt(len(piv[lab]))
            ax.errorbar(m.index, 100 * m.values, yerr=100 * se.values, label=lab, color=c, marker="o", ms=3, capsize=2)
        ax.set_title(f"gain spread, drop depth {depth} (trials 21-200)")
        ax.set_xlabel("gain_sd")
    axes[0].set_ylabel("accuracy % (10 fake people x 18 networks)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=120)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    (OUT / "report.json").write_text(json.dumps({"summary": rows, "curves": curves}, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).drop(columns=["per_value_diff_pts"]).round(2).to_string(index=False))
    for k, v in curves.items():
        print(k, {lab: [round(x, 1) for x in v[lab]] for lab in NETS})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--depth", type=float, choices=DEPTHS, required=True)
    s.add_argument("--l-freq", type=float, required=True)
    sub.add_parser("report")
    a = ap.parse_args()
    run_sweep(a.depth, a.l_freq) if a.cmd == "sweep" else report()


if __name__ == "__main__":
    main()
