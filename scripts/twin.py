"""Mirror-twin EEGNet. Pre-registered.

    python -m scripts.run_jobs run --name twin --arms twin --folds dev0-dev5 --seeds 0-2 --l-freq 5.0 --parallel 3
    python -m scripts.twin smoke --fold dev0 --seed 0 --epochs 3 --out <dir>     # run time and memory only
    python -m scripts.twin compare                                               # -> results/twin/

Arm `twin` (model: eegproj/models/twin.py): our EEGNet backbone on the whitened input, every spatial filter used as
it is and mirrored left-to-right, decision = difference of the two streams' scores. Data: exactly the Adapt v3
control's (`scripts.adapt_v3.build("v3_off")`): training people's session 1 whitened with all its trials; validation
and test people's session 2 with the first 20 trials, then the running reference; trials 21-200 scored. The only
change to the input is the scaler: mean 0 and one standard deviation per mirror pair (the mean of the two channels'
values from the standard scaler), so that the scaler commutes with the mirror.

Each job stores per scored test trial (preds.csv.gz): y, the decision value d, the prediction, and s_sum = the sum
of the two streams' scores (the mirror-symmetric quantity; it cannot enter the decision).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

JOBS = Path("results/jobs/twin/twin")
AUG_JOBS = Path("results/jobs/twin/mirror_aug")
OUT = Path("results/twin")
V3OFF = Path("results/jobs/adapt_v3/v3_off")
A_PER_SUBJECT = Path("results/adapt_v3/compare/per_subject_all.csv")   # label A: plain EEGNet on trials 21-200
M8 = Path("results/novel_net/m8_mirror_preds.csv.gz")
FOLDS = [f"dev{k}" for k in range(6)]
SEEDS = (0, 1, 2)
N_REF = 20


def symmetric_scaler(scaler, mirror):
    """Mean 0; SD of each channel = mean of its own and its mirror twin's SD in `scaler`."""
    from eegproj.folds import ChannelScaler
    std = np.asarray(scaler.std_, dtype=np.float64)                     # (1, C, 1)
    sym = ChannelScaler()
    sym.mean_ = np.zeros_like(np.asarray(scaler.mean_, dtype=np.float64))
    sym.std_ = (std + std[:, mirror]) / 2
    return sym


def build_twin(fold, pre, device, cache_dir: str = "cache", with_train: bool = True, scaler=None,
               plain: bool = False) -> dict:
    """`adapt3.build("v3_off")` with the scaler replaced by its mirror-symmetric version (see module docstring).
    with_train False: `scaler` is the stored symmetric scaler of a checkpoint."""
    import torch

    from eegproj.channels import mirror_index
    from eegproj.folds import ChannelScaler
    from scripts.adapt_v3 import build
    if with_train:
        data = build("v3_off", fold, pre, device, cache_dir, plain=plain)
        old = data["scaler"]
        sym = symmetric_scaler(old, mirror_index())
        to = lambda a: torch.as_tensor(np.asarray(a), device=device, dtype=torch.float32)
        data["X"].mul_(to(old.std_)).add_(to(old.mean_)).sub_(to(sym.mean_)).div_(to(sym.std_))   # in place
        data["scaler"], data["scaler_standard"] = sym, old
        return data
    if scaler is None:
        raise ValueError("a scaler is needed when the training people are not built")
    return build("v3_off", fold, pre, device, cache_dir, scaler=scaler, with_train=False, plain=plain)


def score_test(model, data: dict, device) -> pd.DataFrame:
    import torch

    from scripts.adapt_v3 import dataset
    from eegproj.train import make_batches
    te_rows, pos = data["te_rows"], data["pos"]
    te = dataset(data, te_rows)
    model.eval()
    sd, sm = [], []
    with torch.no_grad():
        for batch in make_batches(te, 256, device):
            a, b = model.scores(batch["x"])
            sd.append(a)
            sm.append(b)
    sd, sm = torch.cat(sd), torch.cat(sm)
    d = sd - sm
    cols = {"subject": te.subject, "trial": pos[te_rows] + 1, "y": te.y, "d": d, "pred": (d > 0).long(), "s_sum": sd + sm}
    return pd.DataFrame({k: v.detach().cpu().numpy() for k, v in cols.items()})


def train_twin(fold_name: str, seed: int, l_freq: float, out: Path, cache_dir: str = "cache",
               epochs: int | None = None, plain: bool = False, hp: dict | None = None):
    """plain True: arm `plain_twin` : the same run with no whitening.
    hp: hyperparameter overrides (eegproj.train.split_hp; scripts/hp_search.py). None: the pre-registered run."""
    import torch

    from eegproj.checkpoint import save_checkpoint
    from eegproj.data import PreprocConfig
    from eegproj.folds import ALL_SUBJECTS, dev_folds
    from eegproj.models import build_model
    from eegproj.models.twin import count_parameters_twin
    from eegproj.train import TrainConfig, TrialDataset, fit, get_device, split_hp
    from scripts.adapt_v3 import dataset, logits_of

    train_kw, bb_kw = split_hp(hp)
    if epochs is not None:
        train_kw = {**train_kw, "epochs": epochs}
    t_start = time.time()
    out = Path(out)
    if l_freq != 5.0:
        raise SystemExit(f"the mirror-twin run is pre-registered at l_freq 5.0; got {l_freq}")
    pre = PreprocConfig(l_freq=l_freq)
    fold = {f.name: f for f in dev_folds(ALL_SUBJECTS, n_val=5)}[fold_name]
    device = get_device()
    arm = "plain_twin" if plain else "twin"
    data = build_twin(fold, pre, device, cache_dir, plain=plain)
    L, n_tr = data["L"], data["n_tr"]
    tr = TrialDataset.from_tensors(data["X"][: n_tr * L], data["y"][: n_tr * L], data["subject"][: n_tr * L],
                                   {"row": data["tr_rows"]})
    va = dataset(data, data["va_rows"])

    torch.manual_seed(seed)
    model_kw = {"n_chans": int(data["X"].shape[1]), "n_times": int(data["X"].shape[2]), "sfreq": pre.sfreq,
                **bb_kw}
    model = build_model("twin", **model_kw)
    n_params = count_parameters_twin(model)
    cfg = TrainConfig(seed=seed, **train_kw)
    print(f"{arm} {fold_name} seed {seed}: {len(tr)} training trials, {len(va)} validation trials (21-{L}), "
          f"val {fold.val}, test {fold.test}, l_freq {l_freq}, {cfg}, on {device}, parameters {n_params}", flush=True)
    t0 = time.time()
    model, info = fit(model, tr, va, cfg, device)
    t_fit = time.time() - t0

    lo_va = logits_of(model, va, device)
    val_again = float((lo_va.argmax(1) == va.y).cpu().numpy().mean())
    df = score_test(model, data, device)
    # exact oddness on the scored test trials: the mirrored trial must give minus the decision value
    te = dataset(data, data["te_rows"])
    with torch.no_grad():
        model.eval()
        xb = te.X[:512]
        lo, lo_m = model(xb), model(xb.index_select(1, model.mirror))
        odd_err = float(((lo[:, 1] - lo[:, 0]) + (lo_m[:, 1] - lo_m[:, 0])).abs().max())
        two_err = float((model.two_pass(xb) - lo).abs().max())
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "preds.csv.gz", index=False)
    ps = pd.DataFrame([{"arm": arm, "seed": seed, "fold": fold_name, "subject": int(u),
                        "acc": float((g.pred == g.y).mean()), "n_trials": int(len(g))}
                       for u, g in df.groupby("subject", sort=True)])
    ps["best_epoch"], ps["val_acc"] = info["best"]["epoch"], info["best"]["val_acc"]
    ps.to_csv(out / "per_subject.csv", index=False)
    save_checkpoint(out / "ckpt.pt", model, data["scaler"], {
        "model": "twin", "model_kw": model_kw, "fold": fold_name, "repeat": 0, "seed": seed, "arm": arm,
        "train": fold.train, "val": fold.val, "test": fold.test, "preproc": pre.__dict__, "best": info["best"],
        "n_ref_trials": N_REF, "scored_trials": f"21-{L}", "scaler": "mean 0, one SD per mirror pair",
        "plain": plain, "train_whitening": "none" if plain else "all trials of the session",
        "test_whitening": "none" if plain else "first 20, then running"})
    (out / "history.json").write_text(json.dumps(info["history"]))
    checks = {"val_acc_recomputed": val_again, "val_reproduced": bool(abs(val_again - info["best"]["val_acc"]) < 1e-12),
              "odd_max_abs": odd_err, "two_pass_max_abs": two_err}
    result = {"arm": arm, "fold": fold_name, "seed": seed, "l_freq": l_freq, "best": info["best"],
              "epochs_run": len(info["history"]), "test_acc": float(ps.acc.mean()), "checks": checks,
              "parameters": n_params, "fit_s": t_fit, "wall_s": time.time() - t_start, "train_config": cfg.__dict__,
              "hp": dict(hp or {}),
              "gpu_max_mem_mb": (torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None)}
    tmp = out / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, out / "result.json")                  # written last: its presence means the job is done
    print(f"  -> test acc {result['test_acc']:.4f} (best epoch {info['best']['epoch']}, {result['epochs_run']} "
          f"epochs, fit {t_fit:.0f} s, checks {checks})", flush=True)
    return result


def train_aug(fold_name: str, seed: int, l_freq: float, out: Path, cache_dir: str = "cache",
              epochs: int | None = None):
    """Control arm `mirror_aug` (Channel Reflection as augmentation): the v3_off network (plain EEGNet backbone,
    two logits, 2,362 parameters) trained on the twin's input plus a mirrored copy of every training trial with the
    label flipped. Nothing ties its weights. Scored as it is (d) and on the mirrored test trial (d_mirror)."""
    import torch

    from eegproj.checkpoint import save_checkpoint
    from eegproj.data import PreprocConfig
    from eegproj.folds import ALL_SUBJECTS, dev_folds
    from eegproj.models import build_model
    from eegproj.channels import mirror_index
    from eegproj.train import TrainConfig, TrialDataset, fit, get_device
    from scripts.adapt_v3 import dataset, logits_of

    t_start = time.time()
    out = Path(out)
    if l_freq != 5.0:
        raise SystemExit(f"the mirror-twin run is pre-registered at l_freq 5.0; got {l_freq}")
    pre = PreprocConfig(l_freq=l_freq)
    fold = {f.name: f for f in dev_folds(ALL_SUBJECTS, n_val=5)}[fold_name]
    device = get_device()
    data = build_twin(fold, pre, device, cache_dir)
    L, n_tr = data["L"], data["n_tr"]
    m = torch.as_tensor(mirror_index(), device=device)
    Xtr, ytr, str_ = data["X"][: n_tr * L], data["y"][: n_tr * L], data["subject"][: n_tr * L]
    tr = TrialDataset.from_tensors(torch.cat([Xtr, Xtr.index_select(1, m)]), torch.cat([ytr, 1 - ytr]),
                                   torch.cat([str_, str_]), {"row": torch.cat([data["tr_rows"], data["tr_rows"]])})
    va = dataset(data, data["va_rows"])
    torch.manual_seed(seed)
    model_kw = {"n_chans": int(data["X"].shape[1]), "n_times": int(data["X"].shape[2]), "sfreq": pre.sfreq,
                "conditioning": False}
    model = build_model("adapt3", **model_kw)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    cfg = TrainConfig(seed=seed) if epochs is None else TrainConfig(seed=seed, epochs=epochs)
    print(f"mirror_aug {fold_name} seed {seed}: {len(tr)} training trials (each trial and its mirror), {len(va)} validation "
          f"trials, l_freq {l_freq}, {cfg}, on {device}, parameters {n_params}", flush=True)
    t0 = time.time()
    model, info = fit(model, tr, va, cfg, device)
    t_fit = time.time() - t0
    lo_va = logits_of(model, va, device)
    val_again = float((lo_va.argmax(1) == va.y).cpu().numpy().mean())
    te_rows, pos = data["te_rows"], data["pos"]
    te = dataset(data, te_rows)
    lo = logits_of(model, te, device)
    lo_m = logits_of(model, dataset(data, te_rows, X=te.X.index_select(1, m)), device)
    df = pd.DataFrame({k: v.detach().cpu().numpy() for k, v in {
        "subject": te.subject, "trial": pos[te_rows] + 1, "y": te.y, "d": lo[:, 1] - lo[:, 0], "pred": lo.argmax(1),
        "d_mirror": lo_m[:, 1] - lo_m[:, 0]}.items()})
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "preds.csv.gz", index=False)
    ps = pd.DataFrame([{"arm": "mirror_aug", "seed": seed, "fold": fold_name, "subject": int(u),
                        "acc": float((g.pred == g.y).mean()), "n_trials": int(len(g))}
                       for u, g in df.groupby("subject", sort=True)])
    ps["best_epoch"], ps["val_acc"] = info["best"]["epoch"], info["best"]["val_acc"]
    ps.to_csv(out / "per_subject.csv", index=False)
    save_checkpoint(out / "ckpt.pt", model, data["scaler"], {
        "model": "adapt3", "model_kw": model_kw, "fold": fold_name, "repeat": 0, "seed": seed, "arm": "mirror_aug",
        "train": fold.train, "val": fold.val, "test": fold.test, "preproc": pre.__dict__, "best": info["best"],
        "n_ref_trials": N_REF, "scored_trials": f"21-{L}", "scaler": "mean 0, one SD per mirror pair",
        "train_whitening": "all trials of the session", "test_whitening": "first 20, then running",
        "augmentation": "every training trial also mirrored left-to-right with the label flipped"})
    (out / "history.json").write_text(json.dumps(info["history"]))
    checks = {"val_acc_recomputed": val_again, "val_reproduced": bool(abs(val_again - info["best"]["val_acc"]) < 1e-12)}
    result = {"arm": "mirror_aug", "fold": fold_name, "seed": seed, "l_freq": l_freq, "best": info["best"],
              "epochs_run": len(info["history"]), "test_acc": float(ps.acc.mean()), "checks": checks,
              "parameters": {"total": n_params}, "fit_s": t_fit, "wall_s": time.time() - t_start,
              "train_config": cfg.__dict__,
              "gpu_max_mem_mb": (torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None)}
    tmp = out / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, out / "result.json")
    print(f"  -> test acc {result['test_acc']:.4f} (best epoch {info['best']['epoch']}, {result['epochs_run']} "
          f"epochs, fit {t_fit:.0f} s, checks {checks})", flush=True)
    return result


def smoke(fold_name: str, seed: int, epochs: int, out: Path):
    """A short run for run time and memory only. Accuracies are not printed."""
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        r = train_twin(fold_name, seed, 5.0, out, epochs=epochs)
    print(f"twin {fold_name} seed {seed}: {r['epochs_run']} epochs, fit {r['fit_s']:.1f} s "
          f"({r['fit_s'] / r['epochs_run']:.2f} s per epoch), wall {r['wall_s']:.1f} s, GPU peak {r['gpu_max_mem_mb']:.0f} MB, "
          f"parameters {r['parameters']}, checks {({k: v for k, v in r['checks'].items() if k != 'val_acc_recomputed'})}")


# comparisons (decision rule)

def boot(d, n: int = 10_000, seed: int = 0):
    d = np.asarray(d, dtype=np.float64)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def fmt(d) -> str:
    m, lo, hi = boot(d)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def verdict(d) -> str:
    m, lo, hi = boot(d)
    if lo > 0:
        return "WIN (at least +1, interval clear of zero)" if m >= 1.0 else "better, below the +1 bar"
    return "worse" if hi < 0 else "no detectable difference"


def run_median(d: np.ndarray, warm: int = 10) -> np.ndarray:
    """Causal threshold: for trial k the median of the earlier scored d of the person; 0 for the first `warm`."""
    return np.array([0.0 if k < warm else np.median(d[:k]) for k in range(len(d))])


def per_person(df: pd.DataFrame, col: str) -> pd.Series:
    """Accuracy (%) of sign(col) per person, mean over the seeds."""
    ok = ((df[col] > 0) == (df.y == 1)).astype(float)
    return ok.groupby([df.subject, df.seed]).mean().groupby("subject").mean() * 100


def compare():
    from sklearn.metrics import roc_auc_score
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    tw = []
    runs = []
    for fold in FOLDS:
        for seed in SEEDS:
            d = JOBS / f"{fold}_seed{seed}"
            p = pd.read_csv(d / "preds.csv.gz")
            p["fold"], p["seed"] = fold, seed
            tw.append(p)
            r = json.loads((d / "result.json").read_text())
            runs.append({"fold": fold, "seed": seed, "test_acc": r["test_acc"], "best_epoch": r["best"]["epoch"],
                         "epochs_run": r["epochs_run"], "val_acc": r["best"]["val_acc"], "fit_s": r["fit_s"],
                         "val_reproduced": r["checks"]["val_reproduced"], "odd_max_abs": r["checks"]["odd_max_abs"],
                         "two_pass_max_abs": r["checks"]["two_pass_max_abs"], "parameters": r["parameters"]["total"]})
    T = pd.concat(tw, ignore_index=True)
    runs = pd.DataFrame(runs)
    runs.to_csv(OUT / "runs.csv", index=False)
    M = pd.read_csv(M8)                                  # stored v3_off: d and d_mirror per (fold, seed, subject, trial)
    M["d_tta"] = M.d - M.d_mirror
    key = ["fold", "seed", "subject", "trial"]
    J = M.merge(T[key + ["y", "d", "s_sum"]].rename(columns={"d": "d_twin", "y": "y_twin"}), on=key, validate="one_to_one")
    assert len(J) == len(M) == len(T) == 54 * 180 * 3 and (J.y == J.y_twin).all()
    J = J.sort_values(key).reset_index(drop=True)
    ps = pd.read_csv(A_PER_SUBJECT)                      # plain EEGNet (arm A), rescored on trials 21-200
    eeg = ps[ps.label == "A"].groupby("subject").acc.mean() * 100
    assert len(eeg) == 54

    off, tta, twin = per_person(J, "d"), per_person(J, "d_tta"), per_person(J, "d_twin")
    tab = pd.DataFrame({"eegnet": eeg, "v3_off": off, "v3_off_tta": tta, "twin": twin})
    tab.to_csv(OUT / "per_person.csv")
    say(f"Mirror-twin: {len(runs)} runs; parameters {sorted(runs.parameters.unique())}; validation reproduced {int(runs.val_reproduced.sum())} of {len(runs)}; "
        f"largest |d(x) + d(Px)| {runs.odd_max_abs.max():.1e}; largest one-pass minus two-pass {runs.two_pass_max_abs.max():.1e}; "
        f"best epoch median {runs.best_epoch.median():.0f} (range {runs.best_epoch.min()}-{runs.best_epoch.max()}); fit {runs.fit_s.mean():.0f} s per run")
    say()
    say("Accuracy, trials 21-200 of session 2, 54 people, 3 seeds, 6 dev folds; differences: mean over people [95% bootstrap over people]")
    say(f"  {'arm':44s} {'parameters':>10s} {'accuracy':>9s}   against alignment alone")
    say(f"  {'alignment alone (v3_off, stored)':44s} {2362:10d} {off.mean():8.2f}%")
    say(f"  {'alignment + test-time mirror (stored networks)':44s} {2362:10d} {tta.mean():8.2f}%   {fmt(tta - off)}")
    say(f"  {'mirror-twin (trained)':44s} {int(runs.parameters.iloc[0]):10d} {twin.mean():8.2f}%   {fmt(twin - off)}")
    say()
    say(f"PRIMARY  twin minus alignment alone: {fmt(twin - off)}  -> {verdict(twin - off)};  people higher {(twin > off).sum()}, lower {(twin < off).sum()}")
    say(f"twin minus alignment + test-time mirror: {fmt(twin - tta)}  -> {verdict(twin - tta)}")
    say(f"twin minus plain EEGNet ({eeg.mean():.2f}%): {fmt(twin - eeg)}  -> {verdict(twin - eeg)}")
    say(f"without subject 29: twin minus alignment alone {fmt((twin - off).drop(29))}; twin minus test-time mirror {fmt((twin - tta).drop(29))}")
    ps_seed = lambda col: ((J[col] > 0) == (J.y == 1)).astype(float).groupby([J.seed, J.subject]).mean().groupby("seed").mean() * 100
    say("per seed, twin minus alignment alone: " + ", ".join(f"{v:+.2f}" for v in (ps_seed("d_twin") - ps_seed("d")).values)
        + ";  twin minus test-time mirror: " + ", ".join(f"{v:+.2f}" for v in (ps_seed("d_twin") - ps_seed("d_tta")).values))
    pf = lambda col: ((J[col] > 0) == (J.y == 1)).astype(float).groupby([J.fold, J.subject]).mean().groupby("fold").mean() * 100
    say("per fold, twin minus alignment alone: " + ", ".join(f"{k} {v:+.2f}" for k, v in (pf("d_twin") - pf("d")).items()))
    for cls, name in ((0, "left"), (1, "right")):
        q = J[J.y == cls]
        say(f"  {name}-hand trials: alignment alone {per_person(q, 'd').mean():.2f}, test-time mirror {per_person(q, 'd_tta').mean():.2f}, twin {per_person(q, 'd_twin').mean():.2f}")
    auc = lambda col: J.groupby(["subject", "seed"]).apply(lambda q: roc_auc_score(q.y, q[col]) * 100).groupby("subject").mean()
    a_off, a_tta, a_tw, a_sym = auc("d"), auc("d_tta"), auc("d_twin"), auc("s_sum")
    say(f"AUC per person: alignment alone {a_off.mean():.2f}, test-time mirror {a_tta.mean():.2f}, twin {a_tw.mean():.2f} (twin minus alignment alone {fmt(a_tw - a_off)}; "
        f"minus test-time mirror {fmt(a_tw - a_tta)})")
    say(f"symmetric part of the trained twin (sum of the two streams' scores): AUC {a_sym.mean():.2f}, mean |AUC - 50| {np.abs(a_sym - 50).mean():.2f}, accuracy of its sign {per_person(J, 's_sum').mean():.2f}%")
    # committees of the three seeds
    W = J.pivot_table(index=["subject", "trial", "y"], columns="seed", values=["d", "d_tta", "d_twin"]).reset_index()
    yy, sub = (W["y"] == 1).values, W["subject"].values
    z = lambda name: np.mean([W[(name, s)].values / J[J.seed == s][name].std() for s in SEEDS], axis=0)
    c = lambda v: pd.Series(((v > 0) == yy).astype(float)).groupby(sub).mean() * 100
    say(f"three seeds averaged: alignment alone {c(z('d')).mean():.2f}, test-time mirror {c(z('d_tta')).mean():.2f}, twin {c(z('d_twin')).mean():.2f} "
        f"(twin minus test-time mirror {fmt(c(z('d_twin')) - c(z('d_tta')))})")

    # overlap with the label-free threshold
    say()
    say("Label-free threshold on top (per person; both use the sessions' 50/50 balance):")
    res = {}
    for col, name in (("d", "alignment alone"), ("d_tta", "test-time mirror"), ("d_twin", "twin")):
        g = J.groupby(["fold", "seed", "subject"])[col]            # J is sorted by fold, seed, subject, trial
        J[col + "_med"] = J[col] - g.transform("median")
        J[col + "_run"] = J[col] - g.transform(lambda v: run_median(v.values))
        res[name] = (per_person(J, col), per_person(J, col + "_med"), per_person(J, col + "_run"))
        say(f"  {name:18s}: as is {res[name][0].mean():.2f}; median threshold {res[name][1].mean():.2f} ({fmt(res[name][1] - res[name][0])}); "
            f"causal running median {res[name][2].mean():.2f} ({fmt(res[name][2] - res[name][0])})")
    for k, lab in ((1, "median threshold"), (2, "causal running median")):
        base = res["alignment alone"][0]
        g_thr = res["alignment alone"][k] - base
        for name in ("test-time mirror", "twin"):
            g_mir = res[name][0] - base
            g_both = res[name][k] - base
            say(f"  {lab}, {name}: mirror alone {g_mir.mean():+.2f}, threshold alone {g_thr.mean():+.2f}, both {g_both.mean():+.2f}; "
                f"overlap (sum of the two minus both) {fmt(g_mir + g_thr - g_both)}; threshold still adds on top of the mirror {fmt(res[name][k] - res[name][0])}")
    # optional control: mirror copies in training only (Channel Reflection augmentation)
    if all((AUG_JOBS / f"{f}_seed{s}" / "result.json").exists() for f in FOLDS for s in SEEDS):
        G = pd.concat([pd.read_csv(AUG_JOBS / f"{f}_seed{s}" / "preds.csv.gz").assign(fold=f, seed=s) for f in FOLDS for s in SEEDS])
        G["d_aug"], G["d_aug_tta"] = G.d, G.d - G.d_mirror
        J = J.merge(G[key + ["d_aug", "d_aug_tta"]], on=key, validate="one_to_one")
        aug, aug_tta = per_person(J, "d_aug"), per_person(J, "d_aug_tta")
        tab["mirror_aug"], tab["mirror_aug_tta"] = aug, aug_tta
        tab.to_csv(OUT / "per_person.csv")
        say()
        say("Control: EEGNet + alignment trained with mirror copies and flipped labels (2,362 parameters, weights not tied)")
        say(f"  mirror_aug, scored as it is: {aug.mean():.2f}%   against alignment alone {fmt(aug - off)}")
        say(f"  mirror_aug + test-time mirror: {aug_tta.mean():.2f}%   against alignment alone {fmt(aug_tta - off)}")
        say(f"  twin minus mirror_aug as it is: {fmt(twin - aug)}  -> {verdict(twin - aug)}")
        say(f"  twin minus mirror_aug + test-time mirror: {fmt(twin - aug_tta)}  -> {verdict(twin - aug_tta)}")
        say(f"  mirror_aug: correlation of d(x) with -d(Px) {np.mean([np.corrcoef(g.d, -g.d_mirror)[0, 1] for _, g in G.groupby(['fold', 'seed'])]):.3f} "
            f"(stored v3_off: {np.mean([np.corrcoef(g.d, -g.d_mirror)[0, 1] for _, g in M.groupby(['fold', 'seed'])]):.3f})")
    (OUT / "compare.log").write_text("\n".join(lines) + "\n")
    J.to_csv(OUT / "per_trial.csv.gz", index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("smoke")
    p.add_argument("--fold", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--out", required=True)
    sub.add_parser("compare")
    args = ap.parse_args()
    if args.cmd == "smoke":
        smoke(args.fold, args.seed, args.epochs, Path(args.out))
    else:
        compare()


if __name__ == "__main__":
    main()
