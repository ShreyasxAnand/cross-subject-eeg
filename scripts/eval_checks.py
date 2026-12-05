"""Cheap checks: evaluation only, existing checkpoints, no training.
Pre-registered.

    python -m scripts.eval_checks run         # per-trial predictions -> results/cheap_eval/preds_<fold>.csv.gz
    python -m scripts.eval_checks analyse     # reproduction checks, arms table, comparisons -> results/cheap_eval/
    python -m scripts.eval_checks stopping    # early stopping from the stored validation curves (descriptive)

Networks: the stored A (EEGNet) and B (EEGNet + alignment from all 200 trials of the session), and v2's arm 2
(EEGNet + alignment from the first 20 trials), 6 dev folds x 3 seeds each. Every condition scores each test
person's session-2 trials 21-200. Conditions (label: networks, test-time input):
  A      A, no alignment                    Abn    A, no alignment, batch-norm statistics from trials 1-20
  B      B, all-200 reference               Bf     B, first-20 reference
  Brun   B, running reference               Bwin   B, sliding reference (the 20 trials before)   [exploratory]
  R2     arm 2, first-20 reference          R2bn   arm 2, first-20 reference, batch-norm statistics from trials 1-20
  R2run  arm 2, running reference           R2win  arm 2, sliding reference                       [exploratory]
  R2lw   arm 2, first-20 reference with Ledoit-Wolf shrinkage
Running reference: trial k is whitened with R^-1/2 of the mean trial covariance of trials 1..k-1 (strictly earlier).
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/cheap_eval")
FOLDS = [f"dev{k}" for k in range(6)]
SEEDS = (0, 1, 2)
N_REF = 20
NETS = {"A": Path("results/jobs/adapt/real"), "B": Path("results/jobs/adapt/ea"),
        "R2": Path("results/jobs/adapt_v2/ea_first20")}
# family -> [(label, input kind, batch-norm statistics from the reference trials)]
CONDS = {"A": [("A", "none", False), ("Abn", "none", True)],
         "B": [("B", "all200", False), ("Bf", "first20", False), ("Brun", "run", False), ("Bwin", "win", False)],
         "R2": [("R2", "first20", False), ("R2run", "run", False), ("R2win", "win", False),
                ("R2bn", "first20", True), ("R2lw", "lw", False)]}
# Batching follows how each anchor's stored accuracies were computed: arm 2's job predicted all test people in one
# dataset; scripts/adapt_v2_baselines.py predicted A and B one person at a time. A different batch can flip a trial that
# sits on the decision boundary (cuDNN picks another algorithm; 3 of 58,320 A/B trials in the first run).
STACKED = {"R2"}
STORED = {"A": (Path("results/adapt_v2/rescored/real"), "per_subject.csv"),
          "B": (Path("results/adapt_v2/rescored/ea"), "per_subject.csv"),
          "R2": (NETS["R2"], "per_subject.csv")}
PRIMARY = [("R2run", "R2"), ("Brun", "R2"), ("Brun", "B"), ("Bf", "R2"), ("R2bn", "R2"), ("Abn", "A"),
           ("R2lw", "R2")]
SECONDARY = [("Brun", "Bf")]
EXPLORATORY = [("R2win", "R2"), ("Bwin", "Bf"), ("R2win", "R2run"), ("Bwin", "Brun"), ("R2bn", "A"),
               ("Abn", "R2")]


# references (numpy, float64)

def trial_covs(X: np.ndarray) -> np.ndarray:
    """X (n, C, T) -> per-trial covariances X_i X_i^T / T (n, C, C), as `eegproj.align.ea_matrix` averages them."""
    X = X.astype(np.float64)
    return np.einsum("nct,ndt->ncd", X, X) / X.shape[2]


def inv_sqrt(R: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(R)
    if w.min() <= 0:
        raise ValueError(f"reference covariance not positive definite (min eigenvalue {w.min():.3g})")
    return (V * w ** -0.5) @ V.T


def running_matrices(X: np.ndarray, start: int = N_REF, window: int | None = None) -> np.ndarray:
    """W_k = R_k^-1/2 for trials k = start..n-1 (0-based), R_k = mean covariance of trials 0..k-1 (window None)
    or of the `window` trials before k. Returns (n - start, C, C)."""
    covs = trial_covs(X)
    csum = np.concatenate([np.zeros_like(covs[:1]), np.cumsum(covs, axis=0)])   # csum[k] = sum of covs[:k]
    out = []
    for k in range(start, len(X)):
        lo = 0 if window is None else k - window
        out.append(inv_sqrt((csum[k] - csum[lo]) / (k - lo)))
    return np.stack(out)


def ledoit_wolf_reference(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf shrinkage of the mean trial covariance towards (tr R / C) I, with the trial covariances as the
    samples: rho = min(b2, d2) / d2, b2 = (1/n^2) sum ||C_i - R||_F^2, d2 = ||R - mu I||_F^2."""
    covs = trial_covs(X)
    n, C = covs.shape[:2]
    R = covs.mean(axis=0)
    mu = np.trace(R) / C
    d2 = float(((R - mu * np.eye(C)) ** 2).sum())
    b2 = float(((covs - R) ** 2).sum()) / n ** 2
    rho = min(b2, d2) / d2
    return (1 - rho) * R + rho * mu * np.eye(C), rho


def align_each(X: np.ndarray, Ws: np.ndarray) -> np.ndarray:
    return np.einsum("ncd,ndt->nct", Ws, X.astype(np.float64)).astype(np.float32)


def person_inputs(X: np.ndarray) -> tuple[dict, float]:
    """All test-time inputs for one person's session (X: 200 trials in recording order). Returns
    ({kind: (scored trials 21-200, prepared reference trials 1-20 or None)}, Ledoit-Wolf rho)."""
    from eegproj.align import align, euclidean_align, reference_matrix, split_reference
    ref, use = split_reference(X)
    W20 = reference_matrix(ref)
    R_lw, rho = ledoit_wolf_reference(ref)
    return {
        "none": (use, ref),                                               # as scripts/adapt_v2_baselines.py (A)
        "all200": (euclidean_align(X)[N_REF:], None),                     # as scripts/adapt_v2_baselines.py (B)
        "first20": (align(use, W20), align(ref, W20)),                    # as run_jobs.train_one_v2 (arm 2)
        "run": (align_each(use, running_matrices(X)), None),
        "win": (align_each(use, running_matrices(X, window=N_REF)), None),
        "lw": (align(use, inv_sqrt(R_lw)), None),
    }, rho


# per-person batch-norm statistics

def adapt_bn(model, x_ref):
    """Copy of `model` (eval mode, dropout off) whose batch-norm running mean and variance are those of `x_ref`
    (one batch through the network; learned scale and shift unchanged). The original model is not touched."""
    import torch
    import torch.nn as nn
    m = copy.deepcopy(model)
    m.eval()
    bns = [mod for mod in m.modules() if isinstance(mod, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        raise ValueError("no batch-norm layers")
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None                     # cumulative average: after one batch, exactly that batch's statistics
        bn.train()
    with torch.no_grad():
        m(x_ref)
    m.eval()
    return m


# run

def run():
    import torch

    from eegproj.checkpoint import load_checkpoint
    from eegproj.data import PreprocConfig, load_subject
    from eegproj.train import TrialDataset, get_device, make_batches, predict

    device = get_device()
    OUT.mkdir(parents=True, exist_ok=True)
    pre = PreprocConfig(l_freq=5.0)
    rho_rows = []
    for fold in FOLDS:
        test = load_checkpoint(NETS["A"] / f"{fold}_seed0" / "ckpt.pt")[2]["test"]
        inputs, ys = {}, {}
        for s in test:
            d = load_subject(s, pre, "cache")["2"]
            assert len(d["y"]) == 200
            inputs[s], rho = person_inputs(d["X"])
            ys[s] = d["y"][N_REF:]
            rho_rows.append({"fold": fold, "subject": int(s), "lw_rho": rho})
            del d
        rows = []
        for fam, root in NETS.items():
            for seed in SEEDS:
                model, scaler, meta = load_checkpoint(root / f"{fold}_seed{seed}" / "ckpt.pt", device)
                assert meta["test"] == test and meta["preproc"]["l_freq"] == 5.0, (fam, fold, seed)
                for label, kind, bn in CONDS[fam]:
                    preds = {}
                    if not bn and fam in STACKED:  # all test people in one dataset, batches of 256, as the job did
                        X = np.concatenate([scaler.transform(inputs[s][kind][0]) for s in test])
                        subj = np.concatenate([np.full(len(ys[s]), s) for s in test])
                        p, y, sub = predict(model, make_batches(TrialDataset(X, np.concatenate([ys[s] for s in test]),
                                                                             subj), 256, device), device)
                        for s in test:
                            assert (y[sub == s] == ys[s]).all()
                            preds[s] = p[sub == s]
                    else:                         # one person per dataset (one batch of 180), as the rescoring did
                        for s in test:
                            use, ref = inputs[s][kind]
                            m2 = adapt_bn(model, torch.from_numpy(scaler.transform(ref)).to(device)) if bn else model
                            p, y, _ = predict(m2, make_batches(TrialDataset(scaler.transform(use), ys[s],
                                                                            np.full(len(use), s)), 256, device), device)
                            preds[s] = p
                    for s in test:
                        rows.append(pd.DataFrame({"label": label, "fold": fold, "seed": seed, "subject": int(s),
                                                  "trial": np.arange(N_REF + 1, 201), "y": ys[s], "pred": preds[s]}))
        pd.concat(rows).to_csv(OUT / f"preds_{fold}.csv.gz", index=False)
        print(f"{fold}: {len(rows)} person-runs", flush=True)
    pd.DataFrame(rho_rows).to_csv(OUT / "lw_rho.csv", index=False)


# analyse

def crossed_seed_ci(t_seed: dict, a: str, b: str, fold: pd.Series, n: int = 10_000, seed: int = 1):
    """Descriptive: resample the 3 seeds once per draw (the same for every fold: seeds are crossed with folds)
    and people within fold."""
    rng = np.random.default_rng(seed)
    D = (t_seed[a] - t_seed[b]) * 100
    blocks = [fold[fold == f].index for f in FOLDS]
    out = np.empty(n)
    for i in range(n):
        sd = rng.integers(0, 3, 3)
        vals = [D.loc[idx].values[rng.integers(0, len(idx), len(idx))][:, sd].mean(axis=1) for idx in blocks]
        out[i] = np.concatenate(vals).mean()
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def analyse():
    from scripts.adapt_v2_compare import arms_table, person_table
    from scripts.adapt_v1_compare import compare

    pr = pd.concat([pd.read_csv(OUT / f"preds_{f}.csv.gz") for f in FOLDS], ignore_index=True)
    pr["ok"] = pr.y == pr.pred
    df = pr.groupby(["label", "fold", "seed", "subject"]).ok.agg(acc="mean", n_trials="size").reset_index()
    assert (df.n_trials == 180).all()
    # reproduction: the three anchors equal the stored per-person accuracies exactly
    for fam, (root, fn) in STORED.items():
        for f in FOLDS:
            for s in SEEDS:
                old = pd.read_csv(root / f"{f}_seed{s}" / fn).set_index("subject").acc.sort_index()
                new = df[(df.label == fam) & (df.fold == f) & (df.seed == s)].set_index("subject").acc.sort_index()
                if not np.array_equal(old.values, new.values) or not old.index.equals(new.index):
                    raise SystemExit(f"reproduction failed: {fam} {f} seed {s}")
    print("reproduction: A, B, R2 equal the stored per-person accuracies exactly (54 runs)")
    labels = [lab for fam in CONDS.values() for lab, _, _ in fam]
    df.to_csv(OUT / "per_subject_all.csv", index=False)
    t = person_table(df)
    assert len(t) == 54 and t[labels].notna().all().all()
    t.to_csv(OUT / "per_person_seedmean.csv")
    at = arms_table(df, t, labels)
    at.to_csv(OUT / "arms_table.csv", index=False)
    t_seed = {lab: df[df.label == lab].pivot_table(index="subject", columns="seed", values="acc") for lab in labels}
    comps = []
    for kind, pairs in (("primary", PRIMARY), ("secondary", SECONDARY), ("exploratory", EXPLORATORY)):
        for a, b in pairs:
            c = compare(t, a, b)                       # fresh rng(0) per comparison, ties rounded
            c["kind"] = kind
            c["crossed_seed_ci"] = crossed_seed_ci(t_seed, a, b, t["fold"])
            ps = (t_seed[a] - t_seed[b]).mean() * 100
            c["per_seed"] = [float(x) for x in ps.values]
            comps.append(c)
    cp = pd.DataFrame(comps)
    cp.to_csv(OUT / "comparisons.csv", index=False)
    # exploratory: offline run (trials 21-100) and online run (101-200)
    pr["half"] = np.where(pr.trial <= 100, "21-100", "101-200")
    h = pr.groupby(["label", "half", "subject", "seed"]).ok.mean().groupby(["label", "half", "subject"]).mean()
    hp = h.unstack("label") * 100
    halves = []
    for a, b in PRIMARY + [("R2win", "R2"), ("Bwin", "Bf")]:
        for half in ("21-100", "101-200"):
            d = (hp.loc[half][a] - hp.loc[half][b]).values
            rng = np.random.default_rng(0)
            bt = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10_000)])
            halves.append({"comparison": f"{a} vs {b}", "trials": half, "mean": float(d.mean()),
                           "ci_lo": float(np.percentile(bt, 2.5)), "ci_hi": float(np.percentile(bt, 97.5))})
    pd.DataFrame(halves).to_csv(OUT / "halves.csv", index=False)
    rho = pd.read_csv(OUT / "lw_rho.csv")
    res = {"arms": at.to_dict("records"), "comparisons": comps, "halves": halves,
           "lw_rho": {"median": float(rho.lw_rho.median()), "min": float(rho.lw_rho.min()),
                      "max": float(rho.lw_rho.max())}}
    (OUT / "report.json").write_text(json.dumps(res, indent=1))
    pd.set_option("display.width", 250)
    print(at[["arm", "mean", "median", "sd_people", "below_70", "seed0", "seed1", "seed2"] + FOLDS]
          .round(2).to_string(index=False))
    print()
    cols = ["kind", "comparison", "mean_diff_pts", "ci_lo", "ci_hi", "verdict", "people_higher", "people_lower",
            "people_equal", "fold_mean_diff_pts", "fold_t_ci_lo", "fold_t_ci_hi", "folds_favouring",
            "crossed_seed_ci", "per_seed"]
    print(cp[cols].round(3).to_string(index=False))
    print()
    print(pd.DataFrame(halves).round(2).to_string(index=False))
    print(f"\nLedoit-Wolf rho: median {rho.lw_rho.median():.4f}, range {rho.lw_rho.min():.4f}-{rho.lw_rho.max():.4f}")


# early stopping (descriptive)

STOP_ARMS = {"A": Path("results/jobs/adapt/real"), "B": Path("results/jobs/adapt/ea"),
             "R1": Path("results/jobs/adapt_v2/ea_rest"), "R2": NETS["R2"],
             "V2": Path("results/jobs/adapt_v2/adapt2"), "V2c": Path("results/jobs/adapt_v2/adapt2_const")}


def stopping():
    rows = []
    for arm, root in STOP_ARMS.items():
        for f in FOLDS:
            for s in SEEDS:
                h = pd.DataFrame(json.loads((root / f"{f}_seed{s}" / "history.json").read_text()))
                v = h.val_acc.values * 100
                best = int(v.argmax())
                sm = pd.Series(v).rolling(5).mean().values             # trailing 5-epoch mean
                sm_best = int(np.nanargmax(sm))
                last10 = v[-10:]
                rows.append({"arm": arm, "fold": f, "seed": s, "epochs_run": len(v), "best_epoch": best,
                             "best_val": v[best], "val_after_best_mean": float(v[best + 1:].mean()),
                             "val_last10_mean": float(last10.mean()),
                             "last10_slope_per_10ep": float(np.polyfit(np.arange(10), last10, 1)[0] * 10),
                             "smoothed_best_epoch": sm_best, "smoothed_best_val": float(sm[sm_best]),
                             "epoch_sd": float(np.diff(v).std()),
                             "lr_frac_at_best": float(0.5 * (1 + np.cos(np.pi * (best + 1) / 100))),
                             "train_loss_at_best": float(h.train_loss[best]),
                             "train_loss_last": float(h.train_loss.values[-1])})
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "stopping_runs.csv", index=False)
    g = d.groupby("arm", sort=False).agg(
        epochs=("epochs_run", "mean"), best_epoch=("best_epoch", "mean"), best_lt15=("best_epoch", lambda x: (x < 15).sum()),
        best_val=("best_val", "mean"), after_best=("val_after_best_mean", "mean"), last10=("val_last10_mean", "mean"),
        last10_slope=("last10_slope_per_10ep", "mean"), smoothed_best_epoch=("smoothed_best_epoch", "mean"),
        smoothed_best_val=("smoothed_best_val", "mean"), epoch_sd=("epoch_sd", "mean"),
        lr_at_best=("lr_frac_at_best", "mean"), loss_at_best=("train_loss_at_best", "mean"),
        loss_last=("train_loss_last", "mean"))
    g.to_csv(OUT / "stopping_summary.csv")
    pd.set_option("display.width", 250)
    print(g.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyse", "stopping"])
    {"run": run, "analyse": analyse, "stopping": stopping}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
