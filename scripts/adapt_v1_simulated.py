"""Answer key for the Adapt comparison (pre-registered). No training: fake people from the frozen simulator (B2u + B1, the Stage 3 rerun's
`combo:common_fold_unitgain+filter_mne`; B2u fitted per fold on that fold's training people) with 60 s rest,
swept in rhythm speed (mu_freq) and gain spread (gain_sd) at drop depth 0.5 and 0.2, scored by the batch's
A (EEGNet, arm real) and D (Adapt, arm adapt) networks, 6 folds x 3 seeds each. Fold k's networks score fold k's
version of each fake person. D reads the fake person's full 60 s rest, turned into the 13 log-power bins and
standardised with that network's stored training-people rest statistics (as a test person).

    python -m scripts.adapt_v1_simulated sweep --dial mu_freq --depth 0.5 --l-freq 5.0   # one process each
    python -m scripts.adapt_v1_simulated report

Output: results/adapt/answer_key/parts/<dial>_depth<d>.csv, summary.csv, curves.png, report.json.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

JOBS = Path("results/jobs/adapt")
OUT = Path("results/adapt/answer_key")
SCORECARD_CKPT, SCORE_ROOT = "results/eegnet_dev_hp5", "results/hp5"     # only the preprocessing and B2u base
VARIANT = "combo:common_fold_unitgain+filter_mne"
EXTRA = {"base": "B0_baseline"}
DIALS = ("mu_freq", "gain_sd")
DEPTHS = (0.5, 0.2)
FOLDS = [f"dev{k}" for k in range(6)]
SEEDS = (0, 1, 2)
REPEATS, TRIALS, REST_S, SEED = 10, 200, 60.0, 0
N_BOOT = 2000


def load_networks(arm: str, device) -> dict:
    """{fold: [(seed, model, scaler, meta), ...]} for the batch's arm."""
    from eegproj.checkpoint import load_checkpoint
    nets = {}
    for f in FOLDS:
        for s in SEEDS:
            p = JOBS / arm / f"{f}_seed{s}" / "ckpt.pt"
            if not (p.parent / "result.json").exists():
                raise SystemExit(f"missing finished job {p.parent}")
            nets.setdefault(f, []).append((s, *load_checkpoint(p, device)))
    return nets


def setup(l_freq: float):
    import scripts.sim_scorecard as rs
    from eegproj.data import PreprocConfig
    from eegproj.folds import ALL_SUBJECTS, dev_folds
    rs.configure(SCORECARD_CKPT, SCORE_ROOT)
    pre = PreprocConfig(l_freq=l_freq)
    if rs.PRE != pre or l_freq != 5.0:
        raise SystemExit(f"preprocessing mismatch: scorecard {rs.PRE} vs {pre}")
    folds = {f.name: f for f in dev_folds(ALL_SUBJECTS, n_val=5)}
    pseudo = [(f, None, None, {"train": folds[f].train}) for f in FOLDS]      # B2u needs only the training people
    return pre, rs.variant_factory(VARIANT, pseudo, EXTRA)


def rest_input(person: dict, meta: dict, sfreq: float):
    from eegproj.rest_features import full_features
    f = full_features(person["rest"], sfreq)
    return ((f - np.asarray(meta["rest_mean"], np.float32)) / np.asarray(meta["rest_std"], np.float32)).astype(
        np.float32)


def score(model, scaler, meta, person: dict, device, sfreq: float) -> float:
    import torch
    from eegproj.train import forward
    X = torch.from_numpy(scaler.transform(person["X"])).to(device)
    batch = {"x": X}
    if meta["model"] == "adapt" and meta["model_kw"].get("conditioning"):
        feats = torch.from_numpy(rest_input(person, meta, sfreq)).to(device)
        batch["rest"] = feats[None].expand(len(X), -1, -1)
    with torch.no_grad():
        model.eval()
        pred = forward(model, batch).argmax(1).cpu().numpy()
    return float((pred == person["y"]).mean())


def run_sweep(dial: str, depth: float, l_freq: float):
    from eegproj.dialtest import SWEEP
    from eegproj.sim import Dials, build_head_model, simulate_person
    from eegproj.train import get_device
    out = OUT / "parts" / f"{dial}_depth{depth}.csv"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    device = get_device()
    pre, realism_for = setup(l_freq)
    head = build_head_model()
    nets = {arm: load_networks(arm, device) for arm in ("real", "adapt")}
    rows, t0 = [], time.time()
    for value in SWEEP[dial]:
        dials = replace(Dials(), erd_depth=depth, **{dial: value})
        for r in range(REPEATS):
            row = {"dial": dial, "depth": depth, "value": value, "repeat": r}
            for f in FOLDS:
                key, real, *ov = realism_for(r, f)
                assert not (ov and ov[0])
                person = simulate_person(dials, head, n_trials=TRIALS, rest_seconds=REST_S, seed=SEED + r, cfg=pre,
                                         realism=real)
                row[f"instance_{f}"] = key
                for arm in ("real", "adapt"):
                    for s, model, scaler, meta in nets[arm][f]:
                        row[f"acc_{arm}_{f}_s{s}"] = score(model, scaler, meta, person, device, pre.sfreq)
            for arm in ("real", "adapt"):
                row[f"acc_{arm}"] = float(np.mean([row[f"acc_{arm}_{f}_s{s}"] for f in FOLDS for s in SEEDS]))
            rows.append(row)
        last = pd.DataFrame(rows[-REPEATS:])
        print(f"{dial} = {value:<5g} depth {depth}: A {last.acc_real.mean():.3f}  D {last.acc_adapt.mean():.3f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def falls(piv_a: pd.DataFrame, piv_d: pd.DataFrame, pick) -> tuple[float, float]:
    ca, cd = piv_a.loc[pick].mean(), piv_d.loc[pick].mean()
    return float(ca.max() - ca.min()), float(cd.max() - cd.min())


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, curves = [], {}
    fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
    for i, (dial, depth) in enumerate([(d, z) for z in DEPTHS for d in DIALS]):
        df = pd.read_csv(OUT / "parts" / f"{dial}_depth{depth}.csv")
        pa = df.pivot(index="repeat", columns="value", values="acc_real")
        pd_ = df.pivot(index="repeat", columns="value", values="acc_adapt")
        fa, fd = falls(pa, pd_, pa.index.values)
        rng = np.random.default_rng(0)                    # numpy seed 0 for each comparison (pre-registration)
        boot = np.array([falls(pa, pd_, rng.choice(pa.index.values, len(pa))) for _ in range(N_BOOT)])
        diff = boot[:, 1] - boot[:, 0]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        verdict = "smaller" if hi < 0 else ("larger" if lo > 0 else "no detectable difference")
        ca, cd = pa.mean(), pd_.mean()
        rows.append({"dial": dial, "depth": depth, "fall_A": fa, "fall_D": fd, "diff_D_minus_A": fd - fa,
                     "diff_ci_lo": lo, "diff_ci_hi": hi, "verdict_D_fall": verdict,
                     "fall_A_ci": list(np.percentile(boot[:, 0], [2.5, 97.5])),
                     "fall_D_ci": list(np.percentile(boot[:, 1], [2.5, 97.5])),
                     "mean_A": float(ca.mean()), "mean_D": float(cd.mean()),
                     "best_A": float(ca.idxmax()), "worst_A": float(ca.idxmin()),
                     "best_D": float(cd.idxmax()), "worst_D": float(cd.idxmin())})
        curves[f"{dial}_depth{depth}"] = {"value": ca.index.tolist(), "A": ca.tolist(), "D": cd.tolist(),
                                          "A_sem": (pa.std() / np.sqrt(len(pa))).tolist(),
                                          "D_sem": (pd_.std() / np.sqrt(len(pd_))).tolist()}
        ax = axes[i]
        for lab, c, piv in (("A EEGNet", "C0", pa), ("D Adapt", "C3", pd_)):
            m, se = piv.mean(), piv.std() / np.sqrt(len(piv))
            ax.errorbar(m.index, m.values, yerr=se.values, label=lab, color=c, marker="o", ms=3, capsize=2)
        ax.axhline(0.5, color="grey", lw=0.5)
        ax.set_title(f"{dial}, drop depth {depth}\nfall A {100 * fa:.1f}, D {100 * fd:.1f} "
                     f"(D-A {100 * (fd - fa):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}])", fontsize=9)
        ax.set_xlabel(dial)
    axes[0].set_ylabel("accuracy (10 fake people x 18 networks)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=120)
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "summary.csv", index=False)
    (OUT / "report.json").write_text(json.dumps({"summary": rows, "curves": curves}, indent=1, default=float))
    print(summ.to_string())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--dial", choices=DIALS, required=True)
    s.add_argument("--depth", type=float, choices=DEPTHS, required=True)
    s.add_argument("--l-freq", type=float, required=True)
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "sweep":
        run_sweep(a.dial, a.depth, a.l_freq)
    else:
        report()


if __name__ == "__main__":
    main()
