"""Train one Stage 1 fold exactly as `main.py baseline` does and record timing and the full history.

Used to time training and to check that a faster data path gives the same training run.
Nothing is saved under results/ except the JSON named by --out (no checkpoint).

    python -m scripts.bench_train --fold dev0 --l-freq 5.0 --loader dataloader --out bench/a.json
    python -m scripts.bench_train --fold dev0 --l-freq 5.0 --loader device --out bench/b.json

The seed is what run_baseline gives repeat 0 of the fold (its index: dev0 -> 0) unless --seed is given.
"""
from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

import numpy as np
import torch

from eegproj.data import PreprocConfig, load_subjects
from eegproj.folds import ALL_SUBJECTS, ChannelScaler, dev_folds
from eegproj.models import build_model
from eegproj import train as T
from main import stack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="dev0")
    ap.add_argument("--seed", type=int, help="default: the fold's index, as run_baseline's repeat 0")
    ap.add_argument("--l-freq", type=float, required=True)
    ap.add_argument("--loader", choices=["dataloader", "device"], default="dataloader")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--deterministic", action="store_true",
                    help="cuDNN deterministic algorithms (check only; normal training does not set this)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.deterministic:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False

    t_start = time.time()
    pre = PreprocConfig(l_freq=args.l_freq)
    folds = dev_folds(ALL_SUBJECTS, n_val=5)
    i = [f.name for f in folds].index(args.fold)
    fold = folds[i]
    seed = i if args.seed is None else args.seed
    data = load_subjects(ALL_SUBJECTS, pre, args.cache_dir)
    Xtr, ytr, str_ = stack(data, fold.train, "1")
    Xva, yva, sva = stack(data, fold.val, "2")
    Xte, yte, ste = stack(data, fold.test, "2")
    del data
    scaler = ChannelScaler().fit(Xtr)
    tr = T.TrialDataset(scaler.transform(Xtr), ytr, str_)
    va = T.TrialDataset(scaler.transform(Xva), yva, sva)
    te = T.TrialDataset(scaler.transform(Xte), yte, ste)
    device = T.get_device()
    t_loaded = time.time()

    torch.manual_seed(seed)
    model = build_model("eegnet", n_chans=Xtr.shape[1], n_times=Xtr.shape[2], sfreq=pre.sfreq)
    cfg = T.TrainConfig(epochs=args.epochs, lr=args.lr, patience=args.patience, seed=seed)
    # The device path's switch is only passed when fit() has one, so this script also times older code.
    kw = {"on_device": args.loader == "device"} if "on_device" in inspect.signature(T.fit).parameters else {}
    if args.loader == "device" and not kw:
        raise SystemExit("this train.py has no device data path")
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    model, info = T.fit(model, tr, va, cfg, device, log_every=0, **kw)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_fit = time.time() - t0
    loader = T.make_batches(te, 256, device, on_device=kw.get("on_device", False)) if hasattr(T, "make_batches") \
        else torch.utils.data.DataLoader(te, batch_size=256)
    p, y, s = T.predict(model, loader, device)
    per_subject = {int(u): float((p[s == u] == y[s == u]).mean()) for u in np.unique(s)}

    n_ep = len(info["history"])
    out = {
        "fold": fold.name, "seed": seed, "loader": args.loader, "deterministic": args.deterministic, "l_freq": args.l_freq, "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "wall_s": time.time() - t_start, "load_s": t_loaded - t_start, "fit_s": t_fit,
        "epochs_run": n_ep, "s_per_epoch": t_fit / n_ep,
        "best": info["best"], "history": info["history"],
        "test_acc": float(np.mean(list(per_subject.values()))), "per_subject": per_subject,
        "test_pred_sha": __import__("hashlib").sha256(p.astype(np.int64).tobytes()).hexdigest(),
        "max_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"{fold.name} seed {seed} [{args.loader}]: {n_ep} epochs, fit {t_fit:.1f} s ({t_fit / n_ep:.2f} s/epoch), "
          f"wall {out['wall_s']:.1f} s, best epoch {info['best']['epoch']} val {info['best']['val_acc']:.4f}, "
          f"test {out['test_acc']:.4f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
