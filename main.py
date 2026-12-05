"""Entry point.

    python main.py baseline --model eegnet --folds dev          # 6 dev folds
    python main.py baseline --model eegnet --folds dev --only dev0 --subjects 1-12   # quick smoke test
    python main.py baseline --model eegnet --folds loso --repeats 5                  # final run

Results are written to results/<run name>/per_subject.csv.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eegproj.checkpoint import save_checkpoint
from eegproj.data import PreprocConfig, load_subjects
from eegproj.folds import ALL_SUBJECTS, ChannelScaler, dev_folds, loso_folds
from eegproj.models import build_model
from eegproj.train import TrainConfig, TrialDataset, fit, get_device, make_batches, predict


def parse_subjects(spec: str | None) -> list[int]:
    if not spec:
        return ALL_SUBJECTS
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def stack(data: dict, subjects: list[int], session: str):
    X = np.concatenate([data[s][session]["X"] for s in subjects])
    y = np.concatenate([data[s][session]["y"] for s in subjects])
    sub = np.concatenate([np.full(len(data[s][session]["y"]), s) for s in subjects])
    return X, y, sub


def run_baseline(args):
    subjects = parse_subjects(args.subjects)
    pre = PreprocConfig(car=args.car, **({} if args.l_freq is None else {"l_freq": args.l_freq}))
    n_val = max(1, min(5, len(subjects) // 6))
    folds = (dev_folds(subjects, n_val=n_val) if args.folds == "dev" else loso_folds(subjects, n_val=n_val))
    if args.only:
        folds = [f for f in folds if f.name in args.only.split(",")]

    print(f"Loading {len(subjects)} subjects (first run downloads and caches them)...")
    data = load_subjects(subjects, pre, args.cache_dir)

    device = get_device()
    on_device = None if args.data_path is None else args.data_path == "device"
    run_name = args.name or f"{args.model}_{args.folds}_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir = Path("results") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({**vars(args), "preproc": pre.__dict__}, indent=2))

    rows = []
    for rep in range(args.repeats):
        for i, fold in enumerate(folds):
            seed = 1000 * rep + i
            Xtr, ytr, str_ = stack(data, fold.train, "1")
            Xva, yva, sva = stack(data, fold.val, "2")
            Xte, yte, ste = stack(data, fold.test, "2")
            scaler = ChannelScaler().fit(Xtr)
            tr = TrialDataset(scaler.transform(Xtr), ytr, str_)
            va = TrialDataset(scaler.transform(Xva), yva, sva)
            te = TrialDataset(scaler.transform(Xte), yte, ste)

            torch.manual_seed(seed)
            model_kw = {"n_chans": Xtr.shape[1], "n_times": Xtr.shape[2], "sfreq": pre.sfreq}
            if args.pool1 and args.model == "eegnet":
                model_kw["pool1_kernel_size"] = args.pool1
            model = build_model(args.model, **model_kw)
            cfg = TrainConfig(epochs=args.epochs, lr=args.lr, patience=args.patience, seed=seed)
            print(f"[rep {rep}] {fold.name}: train {len(fold.train)} people / {len(ytr)} trials, "
                  f"val {fold.val}, test {fold.test}  on {device}")
            model, info = fit(model, tr, va, cfg, device, on_device=on_device)
            save_checkpoint(out_dir / "ckpt" / f"{fold.name}_rep{rep}.pt", model, scaler, {
                "model": args.model, "model_kw": model_kw, "fold": fold.name, "repeat": rep, "seed": seed,
                "train": fold.train, "val": fold.val, "test": fold.test,
                "preproc": pre.__dict__, "best": info["best"]})

            p, y, s = predict(model, make_batches(te, 256, device, on_device=on_device), device)
            for subj in np.unique(s):
                m = s == subj
                rows.append({"repeat": rep, "fold": fold.name, "subject": int(subj),
                             "acc": float((p[m] == y[m]).mean()), "n_trials": int(m.sum()),
                             "best_epoch": info["best"]["epoch"], "val_acc": info["best"]["val_acc"]})
            fold_acc = np.mean([r["acc"] for r in rows if r["fold"] == fold.name and r["repeat"] == rep])
            print(f"  -> test acc {fold_acc:.3f} (best epoch {info['best']['epoch']})")
            pd.DataFrame(rows).to_csv(out_dir / "per_subject.csv", index=False)

    df = pd.DataFrame(rows)
    per_subject = df.groupby("subject")["acc"].mean()
    print(f"\n{args.model}: mean {per_subject.mean():.4f} ± {per_subject.std():.4f} "
          f"over {len(per_subject)} unseen people  ->  {out_dir}/per_subject.csv")


def run_realism(args):
    """Stage 2: do fake people look real enough for a network trained on real people to decode them?"""
    from eegproj.fake_eval import load_frozen, score_person
    from eegproj.sim import BETA_DIALS, MAIN_DIALS, build_head_model, sample_dials, simulate_person

    device = get_device()
    frozen = load_frozen(args.ckpt, device)
    pre = PreprocConfig(**frozen[0][3]["preproc"])
    head = build_head_model(cache_dir=args.cache_dir)
    out_dir = Path("results") / (args.name or f"realism_{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    print(f"{len(frozen)} frozen networks from {args.ckpt}; {args.people} fake people x {args.trials} trials")

    rows = []
    for i in range(args.people):
        rng = np.random.default_rng(args.seed + i)
        dials = sample_dials(rng, with_beta=args.beta)
        person = simulate_person(dials, head, n_trials=args.trials, rest_seconds=0.0, seed=rng, cfg=pre)
        row = {"person": i, **dials.as_dict(), "amp_uv": float(person["X"].std())}
        for how in ("real", "self"):
            accs = score_person(person, frozen, device, how)
            row.update({f"acc_{how}_{k}": v for k, v in accs.items()})
            row[f"acc_{how}"] = float(np.mean(list(accs.values())))
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_dir / "realism.csv", index=False)
    df = pd.DataFrame(rows)

    # With n trials, accuracy above this is unlikely by chance (one-sided 5%, normal approximation).
    thr = 0.5 + 1.645 * 0.5 / np.sqrt(args.trials)
    for how, label in (("real", "normalised with the real training people's statistics"),
                       ("self", "normalised with each fake person's own statistics")):
        a = df[f"acc_{how}"]
        print(f"\nFake people, {label}:")
        print(f"  mean accuracy {a.mean():.3f}  (median {a.median():.3f}, min {a.min():.3f}, max {a.max():.3f})")
        print(f"  above chance (> {thr:.3f}): {int((a > thr).sum())} of {len(a)} people;  "
              f"below {1 - thr:.3f} (labels would look flipped): {int((a < 1 - thr).sum())}")
        corr = {d: float(np.corrcoef(df[d], a)[0, 1])
                for d in MAIN_DIALS + ["mu_uv", "bg_psd10"] + (BETA_DIALS if args.beta else [])}
        print("  correlation of accuracy with each dial: " + ", ".join(f"{k} {v:+.2f}" for k, v in corr.items()))
    print(f"\n-> {out_dir}/realism.csv")


def run_dialtest(args):
    """Stage 3: change one dial at a time in fake people and score them with the frozen networks."""
    from eegproj.dialtest import LABELS, summarise, sweep
    from eegproj.fake_eval import load_frozen
    from eegproj.plots import plot_dial_curves
    from eegproj.sim import MAIN_DIALS, build_head_model

    device = get_device()
    frozen = load_frozen(args.ckpt, device)
    pre = PreprocConfig(**frozen[0][3]["preproc"])
    head = build_head_model(cache_dir=args.cache_dir)
    dials = args.dials.split(",") if args.dials else MAIN_DIALS
    out_dir = Path("results") / (args.name or f"dialtest_{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    print(f"{len(frozen)} frozen networks from {args.ckpt}; {args.repeats} fake people x {args.trials} trials per setting")

    df = sweep(frozen, head, pre, device, dials, args.repeats, args.trials, args.seed,
               progress=lambda d, v, a: print(f"  {d:12s} = {v:<5g}  accuracy {a:.3f}", flush=True))
    df.to_csv(out_dir / "dialtest.csv", index=False)
    summary = summarise(df)
    summary.to_csv(out_dir / "summary.csv", index=False)
    plot_dial_curves(df, summary, out_dir / "dial_curves.png")

    print("\nDials ranked by how far accuracy falls across the sweep:")
    for i, r in summary.iterrows():
        print(f"  {i + 1}. {LABELS[r.dial]:42s} falls {100 * r.fall:5.1f} points  "
              f"(best {r.best_acc:.3f} at {r.best_value:g}, worst {r.worst_acc:.3f} at {r.worst_value:g})")
    print(f"\n-> {out_dir}/dialtest.csv, summary.csv, dial_curves.png")


def run_reality(args):
    """Stage 3 reality check: measure the dials on real people and compare with where the curves fall."""
    from scipy.stats import spearmanr

    from eegproj.dialtest import LABELS, measure_fake, measure_real
    from eegproj.fake_eval import load_frozen
    from eegproj.measure import MEASURED
    from eegproj.plots import plot_measure_check, plot_reality
    from eegproj.sim import build_head_model

    frozen = load_frozen(args.ckpt, "cpu")
    pre = PreprocConfig(**frozen[0][3]["preproc"])
    out_dir = Path("results") / (args.name or f"reality_{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    # 1. How well does each measurement recover a dial we set ourselves?
    fake = measure_fake(build_head_model(cache_dir=args.cache_dir), pre, n=args.fake_people)
    fake.to_csv(out_dir / "measure_check.csv", index=False)
    rho_fake = {}
    print(f"Measurement check on {len(fake)} fake people (set value against measured value):")
    for k in MEASURED:
        ok = fake[f"meas_{k}"].notna()
        rho_fake[k] = float(spearmanr(fake.loc[ok, f"true_{k}"], fake.loc[ok, f"meas_{k}"])[0])
        err = (fake.loc[ok, f"meas_{k}"] - fake.loc[ok, f"true_{k}"]).abs().mean()
        print(f"  {LABELS[k]:38s} rank correlation {rho_fake[k]:+.2f}, mean error {err:.2f}, "
              f"not measurable in {int((~ok).sum())}")
    plot_measure_check(fake, rho_fake, out_dir / "measure_check.png")

    # 2. The same measurements on real people, next to the frozen network's accuracy on each.
    subjects = parse_subjects(args.subjects)
    acc = pd.read_csv(Path(args.ckpt) / "per_subject.csv").groupby("subject")["acc"].mean().rename("acc")
    real = measure_real(load_subjects(subjects, pre, args.cache_dir), args.session, pre.sfreq, pre.tmin)
    real = real.merge(acc, on="subject")
    real.to_csv(out_dir / "reality.csv", index=False)

    low = real["acc"] < args.low
    rho_real = {}
    print(f"\n{len(real)} real people, session {args.session}. Low group: accuracy below {args.low:.2f} "
          f"({int(low.sum())} people).")
    print(f"  {'dial':38s} {'rank corr. with accuracy':>26s} {'median, low group':>18s} {'median, others':>15s}")
    for k in MEASURED:
        ok = real[k].notna()
        r, p = spearmanr(real.loc[ok, k], real.loc[ok, "acc"])
        rho_real[k] = (float(r), float(p))
        print(f"  {LABELS[k]:38s} {r:+18.2f} (p={p:.3f}) {real.loc[low, k].median():18.2f} "
              f"{real.loc[~low, k].median():15.2f}   n={int(ok.sum())}")
    curves = pd.read_csv(Path(args.dialtest) / "dialtest.csv")
    plot_reality(real, curves, rho_real, out_dir / "reality.png")
    print(f"\n-> {out_dir}/reality.csv, reality.png, measure_check.csv, measure_check.png")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline", help="Stage 1: cross-subject baseline")
    b.add_argument("--model", default="eegnet", choices=["eegnet", "shallow"])
    b.add_argument("--folds", default="dev", choices=["dev", "loso"])
    b.add_argument("--only", help="comma-separated fold names, e.g. dev0")
    b.add_argument("--subjects", help="e.g. 1-12 or 1,3,5-9 (default: all 54)")
    b.add_argument("--repeats", type=int, default=1)
    b.add_argument("--epochs", type=int, default=100)
    b.add_argument("--patience", type=int, default=20)
    b.add_argument("--lr", type=float, default=1e-3)
    b.add_argument("--pool1", type=int, help="EEGNet first pooling size (default: sfreq/32, i.e. 8 at 250 Hz)")
    b.add_argument("--car", action="store_true", help="common average reference")
    b.add_argument("--l-freq", type=float, help="high-pass edge in Hz (default: PreprocConfig's, 0.5). "
                   "Stored in the checkpoints, so realism / dial tests filter fake people the same way")
    b.add_argument("--cache-dir", default="cache")
    b.add_argument("--data-path", choices=["device", "dataloader"],
                   help="device: data moved to the GPU once, batches by indexing; dataloader: the original "
                   "DataLoader. Same batches in the same order (default: eegproj.train.ON_DEVICE_DEFAULT)")
    b.add_argument("--name")
    r = sub.add_parser("realism", help="Stage 2: score fake people with the frozen real-data networks")
    r.add_argument("--ckpt", default="results/eegnet_dev", help="baseline run directory holding ckpt/*.pt")
    r.add_argument("--people", type=int, default=100)
    r.add_argument("--trials", type=int, default=200)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--beta", choices=["independent", "linked"],
                   help="give fake people a beta rhythm (default: off, the original mu-only simulator)")
    r.add_argument("--cache-dir", default="cache")
    r.add_argument("--name")
    d = sub.add_parser("dialtest", help="Stage 3: sweep one dial at a time on the frozen networks")
    d.add_argument("--ckpt", default="results/eegnet_dev", help="baseline run directory holding ckpt/*.pt")
    d.add_argument("--dials", help="comma-separated (default: the five main dials; mu_uv and bg_psd10 also exist)")
    d.add_argument("--repeats", type=int, default=10, help="fake people per setting")
    d.add_argument("--trials", type=int, default=200)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--cache-dir", default="cache")
    d.add_argument("--name")
    q = sub.add_parser("reality", help="Stage 3: measure the dials on real people and compare with the dial test")
    q.add_argument("--ckpt", default="results/eegnet_dev", help="baseline run directory (per_subject.csv, ckpt/)")
    q.add_argument("--dialtest", default="results/dialtest_eegnet", help="dial-test run directory")
    q.add_argument("--session", default="2", help="session to measure (the one the networks are tested on)")
    q.add_argument("--subjects", help="e.g. 1-12 (default: all 54)")
    q.add_argument("--low", type=float, default=0.70, help="accuracy below this counts as a failure")
    q.add_argument("--fake-people", type=int, default=60, help="fake people used to check the measurements")
    q.add_argument("--cache-dir", default="cache")
    q.add_argument("--name")
    args = ap.parse_args()
    if args.cmd == "baseline":
        run_baseline(args)
    elif args.cmd == "realism":
        run_realism(args)
    elif args.cmd == "dialtest":
        run_dialtest(args)
    elif args.cmd == "reality":
        run_reality(args)


if __name__ == "__main__":
    main()
