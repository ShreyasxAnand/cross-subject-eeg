"""Rescore the stored A (EEGNet, arm real) and B (EEGNet + Euclidean alignment, arm ea) networks on each test
person's trials 21-200 only (the trials every Adapt v2 arm is scored on). No retraining. Pre-registered.

B keeps its definition: its alignment reference is the mean covariance of all 200 trials of the test session
(as trained and as first scored); only the scored trials change.

Check first: scoring all 200 trials must reproduce the stored per_subject.csv exactly.

    python -m scripts.adapt_v2_baselines        # -> results/adapt_v2/rescored/{real,ea}/<fold>_seed<s>/per_subject.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path("results/jobs/adapt")
OUT = Path("results/adapt_v2/rescored")
FOLDS = [f"dev{k}" for k in range(6)]
SEEDS = (0, 1, 2)


def main():
    from eegproj.align import N_REF_TRIALS, euclidean_align
    from eegproj.checkpoint import load_checkpoint
    from eegproj.data import PreprocConfig, load_subject
    from eegproj.train import TrialDataset, get_device, make_batches, predict

    device = get_device()
    cache = {}
    n_checked = 0
    for arm in ("real", "ea"):
        for f in FOLDS:
            for s in SEEDS:
                d = SRC / arm / f"{f}_seed{s}"
                model, scaler, meta = load_checkpoint(d / "ckpt.pt", device)
                pre = PreprocConfig(**meta["preproc"])
                assert pre.l_freq == 5.0
                rows, full = [], []
                for subj in meta["test"]:
                    if subj not in cache:
                        cache[subj] = load_subject(subj, pre)["2"]
                    X, y = cache[subj]["X"], cache[subj]["y"]
                    if arm == "ea":
                        X = euclidean_align(X)                    # B's definition: reference = all 200 trials
                    for which, sl, store in (("all", slice(None), full), ("rest", slice(N_REF_TRIALS, None), rows)):
                        ds = TrialDataset(scaler.transform(X[sl]), y[sl], np.full(len(y[sl]), subj))
                        p, yy, _ = predict(model, make_batches(ds, 256, device), device)
                        store.append({"arm": arm, "seed": s, "fold": f, "subject": int(subj),
                                      "acc": float((p == yy).mean()), "n_trials": int(len(yy))})
                old = pd.read_csv(d / "per_subject.csv").set_index("subject").acc
                new = pd.DataFrame(full).set_index("subject").acc
                if not np.array_equal(old.loc[new.index].values, new.values):
                    raise SystemExit(f"{d}: rescoring all 200 trials does not reproduce per_subject.csv")
                n_checked += 1
                o = OUT / arm / f"{f}_seed{s}"
                o.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(o / "per_subject.csv", index=False)
    print(f"{n_checked} networks: all-200 rescoring reproduces the stored scores exactly; trials 21-200 -> {OUT}")
    for arm in ("real", "ea"):
        a = pd.concat([pd.read_csv(p) for p in sorted((OUT / arm).glob("*/per_subject.csv"))])
        print(f"  {arm}: mean over people of seed-mean accuracy on trials 21-200: "
              f"{100 * a.groupby('subject').acc.mean().mean():.2f}%")


if __name__ == "__main__":
    main()
