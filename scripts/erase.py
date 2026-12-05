"""Erase. Pre-registered.

    python -m scripts.run_jobs run --name erase --arms erase_p,erase_r --folds dev0-dev5 --seeds 0-2 --l-freq 5.0 \
        --parallel 3
    python -m scripts.erase probe       # linear subject probes on frozen features: P, R, arm 2 -> results/erase/probe/
    python -m scripts.erase compare     # P vs arm 2, P vs R, P vs A (trials 21-200) -> results/erase/compare/

Input pipeline = arm 2's (scripts/run_jobs.train_one_v2, arm ea_first20): each person and session whitened with
R^-1/2 of their own first 20 trials (unlabelled), which are never trained on or scored; trials 21-200 trained on
(training people, session 1), early-stopped on (validation people, session 2) and scored (test people, session 2).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

JOBS = Path("results/jobs/erase")
OUT = Path("results/erase")
FOLDS = [f"dev{k}" for k in range(6)]
SEEDS = (0, 1, 2)
ARM_LAMBDA = {"erase_p": 1.0, "erase_r": 0.0}
NETS = {"P": JOBS / "erase_p", "R": JOBS / "erase_r", "R2": Path("results/jobs/adapt_v2/ea_first20")}
A_RESCORED = Path("results/adapt_v2/rescored/real")


def aligned_trials(subject: int, session: str, pre, cache_dir: str = "cache"):
    """Arm 2's input for one person and session: trials 21-200 whitened with their first 20 trials; labels."""
    from eegproj.align import align, reference_matrix, split_reference
    from eegproj.data import load_subject
    d = load_subject(subject, pre, cache_dir)[session]
    ref, use = split_reference(d["X"])
    _, y = split_reference(d["y"])
    return align(use, reference_matrix(ref)), y


def train_erase(arm: str, fold_name: str, seed: int, l_freq: float, out: Path, cache_dir: str = "cache"):
    import torch

    from eegproj.align import N_REF_TRIALS
    from eegproj.checkpoint import save_checkpoint
    from eegproj.data import PreprocConfig
    from eegproj.folds import ALL_SUBJECTS, ChannelScaler, dev_folds
    from eegproj.models import build_model
    from eegproj.train import TrainConfig, TrialDataset, fit, get_device, make_batches, predict

    t_start = time.time()
    out = Path(out)
    if l_freq != 5.0:
        raise SystemExit(f"Erase is pre-registered at l_freq 5.0; got {l_freq}")
    pre = PreprocConfig(l_freq=l_freq)
    fold = {f.name: f for f in dev_folds(ALL_SUBJECTS, n_val=5)}[fold_name]

    def stack(people, session):
        Xs, ys, ss = [], [], []
        for s in people:
            X, y = aligned_trials(s, session, pre, cache_dir)
            Xs.append(X); ys.append(y); ss.append(np.full(len(y), s))
        return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss)

    Xtr, ytr, str_ = stack(fold.train, "1")
    scaler = ChannelScaler().fit(Xtr)                                              # aligned training trials only
    n_chans, n_times = Xtr.shape[1:]
    tr = TrialDataset(scaler.transform(Xtr), ytr, str_)
    del Xtr
    Xva, yva, sva = stack(fold.val, "2")
    Xte, yte, ste = stack(fold.test, "2")
    va = TrialDataset(scaler.transform(Xva), yva, sva)
    te = TrialDataset(scaler.transform(Xte), yte, ste)
    device = get_device()
    cfg = TrainConfig(seed=seed)

    torch.manual_seed(seed)
    model_kw = {"n_chans": n_chans, "n_times": n_times, "sfreq": pre.sfreq, "n_subjects": len(fold.train),
                "lambda_max": ARM_LAMBDA[arm], "total_epochs": cfg.epochs,
                "batches_per_epoch": len(ytr) // cfg.batch_size}                   # drop_last=True in fit
    model = build_model("erase", **model_kw)
    model.set_training_subjects(fold.train)
    n_params = {"total": sum(p.numel() for p in model.parameters()),
                "backbone": sum(p.numel() for p in model.backbone.parameters()),
                "subject_head": sum(p.numel() for p in model.subject_head.parameters())}
    print(f"{arm} {fold_name} seed {seed}: lambda_max {ARM_LAMBDA[arm]}, {len(ytr)} training trials (21-200), "
          f"val {fold.val}, test {fold.test}, {cfg}, on {device}, parameters {n_params}", flush=True)
    t0 = time.time()
    model, info = fit(model, tr, va, cfg, device)
    t_fit = time.time() - t0
    model.start_epoch(-1)                                                          # close the last epoch's log
    p, y, s = predict(model, make_batches(te, 256, device), device)

    out.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out / "ckpt.pt", model, scaler, {
        "model": "erase", "model_kw": model_kw, "fold": fold_name, "repeat": 0, "seed": seed, "arm": arm,
        "train": fold.train, "val": fold.val, "test": fold.test, "preproc": pre.__dict__, "best": info["best"],
        "ref": "first20", "n_ref_trials": N_REF_TRIALS, "scored_trials": "21-200"})
    (out / "history.json").write_text(json.dumps(info["history"]))
    (out / "subject_log.json").write_text(json.dumps(model.subject_log))
    rows = [{"arm": arm, "seed": seed, "fold": fold_name, "subject": int(u),
             "acc": float((p[s == u] == y[s == u]).mean()), "n_trials": int((s == u).sum()),
             "best_epoch": info["best"]["epoch"], "val_acc": info["best"]["val_acc"]} for u in np.unique(s)]
    pd.DataFrame(rows).to_csv(out / "per_subject.csv", index=False)
    log_at_best = next((r for r in model.subject_log if r["epoch"] == info["best"]["epoch"]), None)
    result = {"arm": arm, "fold": fold_name, "seed": seed, "l_freq": l_freq, "ref": "first20",
              "lambda_max": ARM_LAMBDA[arm], "best": info["best"], "epochs_run": len(info["history"]),
              "test_acc": float(np.mean([r["acc"] for r in rows])), "subject_head_at_best_epoch": log_at_best,
              "parameters": n_params, "fit_s": t_fit, "wall_s": time.time() - t_start, "train_config": cfg.__dict__}
    tmp = out / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, out / "result.json")
    print(f"  -> test acc {result['test_acc']:.4f} (best epoch {info['best']['epoch']}, {result['epochs_run']} "
          f"epochs, subject head at best {log_at_best}, fit {t_fit:.0f} s)", flush=True)


# linear subject probe

def network_features(model, X: np.ndarray, device, batch: int = 512) -> np.ndarray:
    """Frozen features the final classifier reads (eval mode), flattened: (n, 176)."""
    import torch
    model.eval()
    if hasattr(model, "features"):                                # EraseNet
        get = lambda xb: model.features(xb)
    else:                                                         # braindecode EEGNet: input of the classifier
        seen = {}
        model.final_layer.conv_classifier.register_forward_pre_hook(lambda m, inp: seen.__setitem__("f", inp[0]))
        def get(xb):
            model(xb)
            return seen["f"]
    out = []
    with torch.no_grad():
        for a in range(0, len(X), batch):
            out.append(get(torch.from_numpy(X[a:a + batch]).to(device)).flatten(1).cpu().numpy())
    return np.concatenate(out)


def fit_probe(Ftr, ytr, Fte, yte) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(Ftr), ytr)
    return float((clf.predict(sc.transform(Fte)) == yte).mean())


def probe():
    from eegproj.checkpoint import load_checkpoint
    from eegproj.data import PreprocConfig
    from eegproj.folds import ALL_SUBJECTS, dev_folds
    from eegproj.train import get_device
    out = OUT / "probe"
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    pre = PreprocConfig(l_freq=5.0)
    folds = {f.name: f for f in dev_folds(ALL_SUBJECTS, n_val=5)}
    rows = []
    for fname in FOLDS:
        people = folds[fname].train
        data = {sess: [aligned_trials(s, sess, pre) for s in people] for sess in ("1", "2")}
        trial = np.arange(21, 201)
        X1 = np.concatenate([x for x, _ in data["1"]]); X2 = np.concatenate([x for x, _ in data["2"]])
        who1 = np.concatenate([np.full(len(y), i) for i, (_, y) in enumerate(data["1"])])
        who2 = np.concatenate([np.full(len(y), i) for i, (_, y) in enumerate(data["2"])])
        t1 = np.concatenate([trial] * len(people))
        del data
        for lab, root in NETS.items():
            for seed in SEEDS:
                model, scaler, meta = load_checkpoint(root / f"{fname}_seed{seed}" / "ckpt.pt", device)
                assert meta["train"] == people and meta["preproc"]["l_freq"] == 5.0
                F1 = network_features(model, scaler.transform(X1), device)
                F2 = network_features(model, scaler.transform(X2), device)
                first, second = t1 <= 100, t1 > 100
                rows.append({"net": lab, "fold": fname, "seed": seed, "n_people": len(people),
                             "chance": 1 / len(people), "feat_dim": F1.shape[1],
                             "probe_within_session": fit_probe(F1[first], who1[first], F1[second], who1[second]),
                             "probe_across_sessions": fit_probe(F1, who1, F2, who2)})
                print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out / "probe_runs.csv", index=False)
    d = pd.DataFrame(rows)
    summ = d.groupby("net")[["probe_within_session", "probe_across_sessions", "chance"]].agg(["mean", "min", "max"])
    summ.to_csv(out / "probe_summary.csv")
    pairs = {}
    for a, b in (("P", "R"), ("P", "R2"), ("R", "R2")):
        for col in ("probe_within_session", "probe_across_sessions"):
            da = d[d.net == a].set_index(["fold", "seed"])[col]
            db = d[d.net == b].set_index(["fold", "seed"])[col]
            diff = (da - db.loc[da.index]) * 100
            pairs[f"{a}-{b} {col}"] = {"mean_pts": float(diff.mean()), "min": float(diff.min()),
                                       "max": float(diff.max()), "n_runs_lower": int((diff < 0).sum())}
    (out / "probe_report.json").write_text(json.dumps({"summary": json.loads(summ.to_json()), "pairs": pairs},
                                                      indent=1))
    pd.set_option("display.width", 200)
    print(summ.round(4).to_string())
    print(json.dumps(pairs, indent=1))


# comparisons (decision rule)

def compare():
    from scripts.adapt_v2_compare import arms_table, hierarchical, person_table
    from scripts.adapt_v1_compare import compare as rule
    from scripts.eval_checks import crossed_seed_ci
    out = OUT / "compare"
    out.mkdir(parents=True, exist_ok=True)
    src = {"A": A_RESCORED, "R2": NETS["R2"], "P": NETS["P"], "R": NETS["R"]}
    rows = []
    for lab, root in src.items():
        for f in FOLDS:
            for s in SEEDS:
                d = root / f"{f}_seed{s}"
                if lab in ("P", "R") and not (d / "result.json").exists():
                    raise SystemExit(f"missing finished job {d}")
                ps = pd.read_csv(d / "per_subject.csv")
                assert (ps.n_trials == 180).all(), d
                rows.append(ps[["seed", "fold", "subject", "acc", "n_trials"]].assign(label=lab))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(out / "per_subject_all.csv", index=False)
    labels = list(src)
    t = person_table(df)
    assert len(t) == 54 and t[labels].notna().all().all()
    t.to_csv(out / "per_person_seedmean.csv")
    at = arms_table(df, t, labels)
    at.to_csv(out / "arms_table.csv", index=False)
    t_seed = {lab: df[df.label == lab].pivot_table(index="subject", columns="seed", values="acc") for lab in labels}
    comps = []
    for a, b in (("P", "R2"), ("P", "R"), ("P", "A")):
        c = rule(t, a, b)
        c["hier_ci"] = hierarchical(df, a, b)
        c["crossed_seed_ci"] = crossed_seed_ci(t_seed, a, b, t["fold"])
        c["per_seed"] = [float(x) for x in ((t_seed[a] - t_seed[b]).mean() * 100).values]
        comps.append(c)
    cp = pd.DataFrame(comps)
    cp.to_csv(out / "comparisons.csv", index=False)
    runs = []
    for lab in ("P", "R"):
        for f in FOLDS:
            for s in SEEDS:
                r = json.loads((NETS[lab] / f"{f}_seed{s}" / "result.json").read_text())
                h = r["subject_head_at_best_epoch"] or {}
                runs.append({"arm": lab, "fold": f, "seed": s, "epochs": r["epochs_run"],
                             "best_epoch": r["best"]["epoch"], "val_acc": r["best"]["val_acc"], "fit_s": r["fit_s"],
                             "lambda_at_best": h.get("lambda"), "subject_head_acc_at_best": h.get("subject_acc")})
    rd = pd.DataFrame(runs)
    rd.to_csv(out / "runs.csv", index=False)
    (out / "report.json").write_text(json.dumps({"arms": at.to_dict("records"), "comparisons": comps,
                                                  "runs": rd.groupby("arm").mean(numeric_only=True).to_dict("index")},
                                                 indent=1))
    pd.set_option("display.width", 250)
    print(at[["arm", "mean", "median", "sd_people", "below_70", "seed0", "seed1", "seed2"] + FOLDS].round(2)
          .to_string(index=False))
    print()
    cols = ["comparison", "mean_diff_pts", "ci_lo", "ci_hi", "verdict", "people_higher", "people_lower",
            "people_equal", "fold_mean_diff_pts", "fold_t_ci_lo", "fold_t_ci_hi", "folds_favouring", "hier_ci",
            "crossed_seed_ci", "per_seed"]
    print(cp[cols].round(3).to_string(index=False))
    print()
    print(rd.groupby("arm")[["epochs", "best_epoch", "lambda_at_best", "subject_head_acc_at_best", "fit_s"]]
          .mean().round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "compare"])
    {"probe": probe, "compare": compare}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
