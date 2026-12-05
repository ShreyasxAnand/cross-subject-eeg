"""Quick test: does training on fake people help EEGNet decode real people? (pre-registered).
Single seed, 6 dev folds, l_freq 5.0 (from the 5 Hz checkpoints, passed explicitly; defaults unchanged).

Arms:
  real   results/eegnet_dev_hp5 (reused, not retrained)
  orig   real + 40 fake people x 200 trials per fold, every simulator flag off -> results/eegnet_dev_hp5_fakeorig
  fixed  real + the same fake people (same seeds and dials) with B2u + B1 + B5a + onset floor
         (`combo:common_fold_unitgain+filter_mne+onset_fold_floor`)              -> results/eegnet_dev_hp5_fakefixed

Fake person j of fold k (k = 0..5, j = 0..39) uses seed 20000 + 100 k + j (not the realism people 0-99).
Fitted simulator values come only from fold k's 40 training people, session 1 (`sim_scorecard`'s fold
fits). The ChannelScaler is fitted on the real training trials only and applied to real and fake trials.
Validation and test: real people, session 2, exactly as `main.py baseline`.

    python -m scripts.sim_fake_training gen --arm orig            # all 6 folds -> cache/faketrain/orig/devK.npz
    python -m scripts.sim_fake_training gen --arm fixed
    python -m scripts.sim_fake_training train --arm orig --fold dev0
    python -m scripts.sim_fake_training collect --arm orig
    python -m scripts.sim_fake_training compare                   # -> results/faketrain/compare.{json,md}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from eegproj.data import PreprocConfig, load_subject

BASE = Path("results/eegnet_dev_hp5")
OUT = {"orig": Path("results/eegnet_dev_hp5_fakeorig"), "fixed": Path("results/eegnet_dev_hp5_fakefixed")}
FAKE_DIR = Path("cache/faketrain")
REC = Path("results/faketrain")
FOLDS = [f"dev{k}" for k in range(6)]
N_FAKE, N_TRIALS = 40, 200
FIXED_VARIANT = "combo:common_fold_unitgain+filter_mne+onset_fold_floor"
N_BOOT = 2000


def fake_seed(fold: str, j: int) -> int:
    return 20000 + 100 * int(fold[3:]) + j


def base_meta(fold: str) -> dict:
    from eegproj.checkpoint import load_checkpoint
    return load_checkpoint(BASE / "ckpt" / f"{fold}_rep0.pt", "cpu")[2]


def base_pre(meta: dict) -> PreprocConfig:
    pre = PreprocConfig(**meta["preproc"])
    assert pre.l_freq == 5.0, pre
    return pre


# Fake people

def gen(arm: str, folds: list[str]):
    import scripts.sim_scorecard as rs
    from eegproj.fake_eval import load_frozen
    from eegproj.sim import Realism, build_head_model, sample_dials, simulate_person
    rs.configure(str(BASE), "results/hp5")                 # 5 Hz preprocessing and fold fits from session 1
    frozen = load_frozen(BASE, "cpu")
    head = build_head_model()
    extra = {"base": "B0_baseline"}
    realism_for = rs.variant_factory(FIXED_VARIANT, frozen, extra) if arm == "fixed" else None
    (FAKE_DIR / arm).mkdir(parents=True, exist_ok=True)
    (REC / "fakes").mkdir(parents=True, exist_ok=True)
    if arm == "fixed":
        (REC / "fakes" / "fixed_fits.json").write_text(json.dumps(
            {k: v for k, v in extra.items() if isinstance(v, (str, dict))}, indent=2, default=str))
    t0 = time.time()
    for fold in folds:
        name = f"{fold}_rep0"
        pre = base_pre(base_meta(fold))
        X = np.empty((N_FAKE * N_TRIALS, 26, 750), np.float32)
        y = np.empty(N_FAKE * N_TRIALS, np.int64)
        rows = []
        for j in range(N_FAKE):
            i = fake_seed(fold, j)
            rng = np.random.default_rng(i)
            dials = sample_dials(rng)
            real, key = Realism(), "orig"
            if arm == "fixed":
                key, real, *ov = realism_for(i, name)
                if ov and ov[0]:
                    dials = replace(dials, **ov[0])          # erd_onset only; the rng stream is unchanged
            assert dials.erd_ramp == 0.5
            p = simulate_person(dials, head, n_trials=N_TRIALS, rest_seconds=0.0, seed=rng, cfg=pre, realism=real)
            X[j * N_TRIALS:(j + 1) * N_TRIALS], y[j * N_TRIALS:(j + 1) * N_TRIALS] = p["X"], p["y"]
            rows.append({"fold": fold, "j": j, "seed": i, "key": key, **dials.as_dict(), "amp_uv": float(p["X"].std()),
                         "filter": real.filter, "common": real.common_psd is not None,
                         "common_unit_gain": real.common_unit_gain})
        path = FAKE_DIR / arm / f"{fold}.npz"
        tmp = FAKE_DIR / arm / f"{fold}.tmp.npz"
        np.savez(tmp, X=X, y=y)
        tmp.rename(path)
        df = pd.DataFrame(rows)
        df.to_csv(REC / "fakes" / f"{arm}_{fold}.csv", index=False)
        print(f"{arm} {fold}: {N_FAKE} fake people, amp median {df.amp_uv.median():.2f} µV, onset dial median "
              f"{df.erd_onset.median():.3f} (min {df.erd_onset.min():.3f}), sha {sha(path)[:12]}  ({time.time() - t0:.0f} s)",
              flush=True)
        del X, y


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# Training (the same code path as main.py baseline, plus fake trials in the training set)

def stack(people: list[int], session: str, pre: PreprocConfig):
    Xs, ys, ss = [], [], []
    for s in people:
        d = load_subject(s, pre)[session]
        Xs.append(d["X"]), ys.append(d["y"]), ss.append(np.full(len(d["y"]), s))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss)


def train(arm: str, fold: str):
    import torch
    from eegproj.checkpoint import load_checkpoint, save_checkpoint
    from eegproj.folds import ChannelScaler
    from eegproj.models import build_model
    from eegproj.train import TrainConfig, TrialDataset, fit, get_device, predict

    cfg_base = json.loads((BASE / "config.json").read_text())
    _, scaler0, meta = load_checkpoint(BASE / "ckpt" / f"{fold}_rep0.pt", "cpu")
    pre = base_pre(meta)
    seed = meta["seed"]
    device = get_device()

    Xtr, ytr, str_ = stack(meta["train"], "1", pre)
    scaler = ChannelScaler().fit(Xtr)                     # real training trials only
    same = bool(np.array_equal(scaler.mean_, scaler0.mean_) and np.array_equal(scaler.std_, scaler0.std_))
    assert same, "real training data / scaler differ from arm 1"
    fake_path = FAKE_DIR / arm / f"{fold}.npz"
    fake_sha = sha(fake_path)
    n_real = len(ytr)
    X = np.empty((2 * n_real, *Xtr.shape[1:]), np.float32)
    X[:n_real] = scaler.transform(Xtr)
    del Xtr
    z = np.load(fake_path)
    yf = z["y"]
    assert len(yf) == n_real, "fake trials must match the real training trials 1:1"
    X[n_real:] = scaler.transform(z["X"])
    del z
    y = np.concatenate([ytr, yf])
    sub = np.concatenate([str_, -1 - np.repeat(np.arange(N_FAKE), N_TRIALS)])   # fake people: -1 ... -40
    tr = TrialDataset(X, y, sub)
    Xva, yva, sva = stack(meta["val"], "2", pre)
    Xte, yte, ste = stack(meta["test"], "2", pre)
    va = TrialDataset(scaler.transform(Xva), yva, sva)
    te = TrialDataset(scaler.transform(Xte), yte, ste)

    torch.manual_seed(seed)
    model = build_model(meta["model"], **meta["model_kw"])
    tcfg = TrainConfig(epochs=cfg_base["epochs"], lr=cfg_base["lr"], patience=cfg_base["patience"], seed=seed)
    print(f"[{arm}] {fold}: {n_real} real + {len(yf)} fake training trials, val {meta['val']}, test {meta['test']}, "
          f"seed {seed}, {tcfg}, scaler identical to arm 1: {same}, fakes sha {fake_sha[:12]}, on {device}", flush=True)
    t0 = time.time()
    model, info = fit(model, tr, va, tcfg, device)
    out = OUT[arm]
    save_checkpoint(out / "ckpt" / f"{fold}_rep0.pt", model, scaler, {
        **{k: meta[k] for k in ("model", "model_kw", "fold", "repeat", "seed", "train", "val", "test", "preproc")},
        "best": info["best"], "arm": arm, "fake_file": str(fake_path), "fake_sha256": fake_sha,
        "n_fake_trials": int(len(yf)), "fake_variant": FIXED_VARIANT if arm == "fixed" else "all flags off"})
    p, yt, s = predict(model, torch.utils.data.DataLoader(te, batch_size=256), device)
    rows = [{"repeat": 0, "fold": fold, "subject": int(subj), "acc": float((p[s == subj] == yt[s == subj]).mean()),
             "n_trials": int((s == subj).sum()), "best_epoch": info["best"]["epoch"], "val_acc": info["best"]["val_acc"]}
            for subj in np.unique(s)]
    (out / "per_fold").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "per_fold" / f"{fold}.csv", index=False)
    (out / "per_fold" / f"{fold}_history.json").write_text(json.dumps(info["history"]))
    print(f"  -> test acc {np.mean([r['acc'] for r in rows]):.3f} (best epoch {info['best']['epoch']}, "
          f"{len(info['history'])} epochs, {time.time() - t0:.0f} s)", flush=True)


def collect(arm: str):
    out = OUT[arm]
    df = pd.concat([pd.read_csv(out / "per_fold" / f"{f}.csv") for f in FOLDS]).sort_values("subject")
    assert len(df) == 54
    df.to_csv(out / "per_subject.csv", index=False)
    (out / "config.json").write_text(json.dumps({
        "arm": arm, "base": str(BASE), "fake_variant": FIXED_VARIANT if arm == "fixed" else "all flags off",
        "n_fake_people_per_fold": N_FAKE, "n_trials": N_TRIALS, "fake_seeds": "20000 + 100 * fold + j",
        "train_config": json.loads((BASE / "config.json").read_text())}, indent=2))
    print(f"{arm}: mean {df.acc.mean():.4f}, median {df.acc.median():.4f} -> {out}/per_subject.csv")


# Decision rule

def verdict(d: np.ndarray, rng) -> dict:
    """Paired per-person differences (fraction): mean, 95% percentile bootstrap over people, rule."""
    boots = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    m = float(d.mean())
    v = ("helps" if m >= 0.01 and lo > 0 else "hurts" if m <= -0.01 and hi < 0 else "no detectable difference")
    return {"mean": m, "ci": [float(lo), float(hi)], "verdict": v}


def compare():
    from scipy import stats
    acc = {a: pd.read_csv(p / "per_subject.csv").set_index("subject").sort_index()
           for a, p in (("real", BASE), ("orig", OUT["orig"]), ("fixed", OUT["fixed"]))}
    idx = acc["real"].index
    assert all(list(v.index) == list(idx) for v in acc.values()) and len(idx) == 54
    assert all((v.fold == acc["real"].fold).all() for v in acc.values())
    rng = np.random.default_rng(0)
    res = {"arms": {}, "comparisons": {}}
    for a, v in acc.items():
        res["arms"][a] = {"mean": float(v.acc.mean()), "median": float(v.acc.median()), "sd": float(v.acc.std()),
                          "min": float(v.acc.min()), "max": float(v.acc.max()),
                          "folds": v.groupby("fold").acc.mean().round(4).to_dict(),
                          "best_epoch": v.groupby("fold").best_epoch.first().to_dict(),
                          "val_acc": v.groupby("fold").val_acc.first().round(4).to_dict()}
    for b, a in (("orig", "real"), ("fixed", "real"), ("fixed", "orig")):
        d = (acc[b].acc - acc[a].acc).values
        r = verdict(d, rng)
        fd = (acc[b].groupby("fold").acc.mean() - acc[a].groupby("fold").acc.mean())
        r.update({"median": float(np.median(d)), "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
                  "wilcoxon_p": float(stats.wilcoxon(acc[b].acc, acc[a].acc).pvalue) if np.any(d != 0) else 1.0,
                  "fold_diffs": fd.round(4).to_dict()})
        res["comparisons"][f"{b} vs {a}"] = r
    REC.mkdir(parents=True, exist_ok=True)
    (REC / "compare.json").write_text(json.dumps(res, indent=2))
    lab = {"real": "1 real only", "orig": "2 real + original fakes", "fixed": "3 real + fixed fakes"}
    md = ["| arm | mean % | median % | " + " | ".join(FOLDS) + " |", "|---|---|---|" + "---|" * len(FOLDS)]
    for a, v in res["arms"].items():
        md.append(f"| {lab[a]} | {100 * v['mean']:.1f} | {100 * v['median']:.1f} | "
                  + " | ".join(f"{100 * v['folds'][f]:.1f}" for f in FOLDS) + " |")
    md += ["", "| comparison | mean difference, points [95% bootstrap] | median | better / worse | verdict |",
           "|---|---|---|---|---|"]
    for k, r in res["comparisons"].items():
        md.append(f"| {k} | {100 * r['mean']:+.1f} [{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}] | "
                  f"{100 * r['median']:+.1f} | {r['better']} / {r['worse']} | **{r['verdict']}** |")
    (REC / "compare.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--arm", choices=["orig", "fixed"], required=True)
    g.add_argument("--folds", default=",".join(FOLDS))
    t = sub.add_parser("train")
    t.add_argument("--arm", choices=["orig", "fixed"], required=True)
    t.add_argument("--fold", choices=FOLDS, required=True)
    c = sub.add_parser("collect")
    c.add_argument("--arm", choices=["orig", "fixed"], required=True)
    sub.add_parser("compare")
    args = ap.parse_args()
    if args.cmd == "gen":
        gen(args.arm, args.folds.split(","))
    elif args.cmd == "train":
        train(args.arm, args.fold)
    elif args.cmd == "collect":
        collect(args.arm)
    else:
        compare()


if __name__ == "__main__":
    main()
