"""Adapt v3. Pre-registered.

    python -m scripts.run_jobs run --name adapt_v3 --arms v3_off,v3,v3_band --folds dev0-dev5 --seeds 0-2 \
        --l-freq 5.0 --parallel 3
    python -m scripts.adapt_v3 smoke --arm v3 --fold dev0 --seed 0 --epochs 3 --out <dir>   # run time and memory only
    python -m scripts.adapt_v3 recheck --arm v3 --fold dev0 --seed 0     # reload a checkpoint, rebuild the test side,
                                                                       # compare with the stored predictions
    python -m scripts.adapt_v3 compare     # arms table, comparisons, controls -> results/adapt_v3/compare/

Arms (model: eegproj/models/adapt3.py):
  v3_off   our EEGNet backbone on the whitened input (alignment alone; the matched control)
  v3       the same + the reader of the recording's own unlabelled trials (scale and shift on the 16 spatial maps,
           a shift of the two logits)
  v3_band  v3 with whitening per band (eegproj/bands.py)
Whitening, per recording, no labels. Training people (session 1): every trial with the mean covariance of all the
session's trials (as arm B), all trials trained on. Validation and test people (session 2): trials 1-20 with the
mean covariance of those 20 trials (never scored; memory only); trial k >= 21 with the mean covariance of trials
1..k-1 (the cheap checks' Brun input), scored. Early stopping on the validation people's trials 21-200.

Each v3 / v3_band job also stores, per scored test trial (preds.csv.gz): the prediction with the person's own memory,
with another test person's memory (the next in the fold's sorted list, cyclic, same positions), with no memory
(conditioning neutral), with the trial's signal replaced by another scored trial of the same person (leak control:
the memory is the original position's, the label scored against is the original trial's), and with a zero signal.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

JOBS = Path("results/jobs/adapt_v3")
OUT = Path("results/adapt_v3")
FOLDS = [f"dev{k}" for k in range(6)]
SEEDS = (0, 1, 2)
ARMS = ("v3_off", "v3", "v3_band")
PLAIN = {"plain_off": "v3_off", "plain_v3": "v3"}     # plain-input batch: the same arms, no whitening
PLAIN_JOBS = Path("results/jobs/plain")
A_JOBS = Path("results/jobs/adapt/real")              # arm A's stored runs (training-loss check of plain_off)
N_REF = 20                                             # first trials of a test session: memory only, never scored
B_JOBS = Path("results/jobs/adapt/ea")                 # arm B's stored runs (for the training-loss check)
A_RESCORED = Path("results/adapt_v2/rescored/real")    # EEGNet, rescored on trials 21-200
CHEAP = Path("results/cheap_eval")                     # Brun: B's networks with the running reference
PRIMARY = [("v3", "A"), ("v3", "v3_off"), ("v3_band", "v3")]
SECONDARY = [("v3", "Brun"), ("v3_off", "Brun"), ("v3_band", "A"), ("v3_band", "Brun"), ("v3_band", "v3_off")]
CONTROLS = [("v3", "v3_swap"), ("v3", "v3_neutral"), ("v3_band", "v3_band_swap"), ("v3_band", "v3_band_neutral")]
LEAK_PASS = 1.0                                        # points


def prepare(X: np.ndarray, sfreq: float, band: bool, causal: bool, plain: bool = False) -> np.ndarray:
    """One recording (n, C, T) in recording order -> whitened trials, float32 (before the ChannelScaler).
    plain: no whitening, the trials as they are."""
    if plain:
        return np.asarray(X, dtype=np.float32)
    from eegproj.align import align, euclidean_align, reference_matrix
    from eegproj.bands import whiten_bands_causal, whiten_bands_offline
    from scripts.eval_checks import align_each, running_matrices
    if band:
        return whiten_bands_causal(X, sfreq, N_REF) if causal else whiten_bands_offline(X, sfreq)
    if causal:
        return np.concatenate([align(X[:N_REF], reference_matrix(X[:N_REF])),
                               align_each(X[N_REF:], running_matrices(X, start=N_REF))])
    return euclidean_align(X)


def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """A random permutation of 0..n-1 with no fixed point."""
    p = rng.permutation(n)
    fixed = np.flatnonzero(p == np.arange(n))
    if len(fixed) == 1:
        j = (fixed[0] + 1) % n
        p[fixed[0]], p[j] = p[j], p[fixed[0]]
    elif len(fixed) > 1:
        p[fixed] = p[np.roll(fixed, 1)]
    assert (p != np.arange(n)).all() and np.array_equal(np.sort(p), np.arange(n))
    return p


def build(arm: str, fold, pre, device, cache_dir: str = "cache", scaler=None, with_train: bool = True,
          plain: bool = False) -> dict:
    """Prepared, scaled trials of every recording on the device, one recording after another: the training people's
    session 1 (if with_train), then the validation and the test people's session 2. scaler None: fitted on the
    whitened training trials."""
    import torch

    from eegproj.data import load_subject
    from eegproj.folds import ChannelScaler

    band = arm == "v3_band"

    def stack(people, session, causal):
        Xs, ys = [], []
        for s in people:
            d = load_subject(s, pre, cache_dir)[session]
            Xs.append(prepare(d["X"], pre.sfreq, band, causal, plain))
            ys.append(d["y"])
            del d
        return Xs, ys

    parts, ys, people = [], [], []
    if with_train:
        Xs, ys = stack(fold.train, "1", causal=False)
        Xtr = np.concatenate(Xs)
        del Xs
        if scaler is None:
            scaler = ChannelScaler().fit(Xtr)                                       # whitened training trials only
        parts.append(torch.from_numpy(scaler.transform(Xtr)).to(device))
        del Xtr
        people += list(fold.train)
    if scaler is None:
        raise ValueError("a scaler is needed when the training people are not built")
    for grp in (fold.val, fold.test):
        Xg, yg = stack(grp, "2", causal=True)
        parts.append(torch.from_numpy(scaler.transform(np.concatenate(Xg))).to(device))
        ys += yg
        people += list(grp)
        del Xg
    L = len(ys[0])
    if any(len(y) != L for y in ys):
        raise SystemExit(f"recordings of different lengths: {sorted({len(y) for y in ys})}")
    X = torch.cat(parts)
    del parts
    n_tr = len(fold.train) if with_train else 0
    row = torch.arange(X.shape[0], device=device)
    rec, pos = row // L, row % L
    n_va = len(fold.val)
    return {"X": X, "y": torch.from_numpy(np.concatenate(ys)).to(device),
            "subject": torch.from_numpy(np.repeat(np.asarray(people, dtype=np.int64), L)).to(device),
            "L": L, "people": people, "n_tr": n_tr, "n_va": n_va, "scaler": scaler, "pos": pos,
            "tr_rows": row[: n_tr * L],
            "va_rows": row[(rec >= n_tr) & (rec < n_tr + n_va) & (pos >= N_REF)],
            "te_rows": row[(rec >= n_tr + n_va) & (pos >= N_REF)]}


def dataset(data: dict, rows, X=None, mem_row=None):
    from eegproj.train import TrialDataset
    extra = {"row": rows}
    if mem_row is not None:
        extra["mem_row"] = mem_row
    return TrialDataset.from_tensors(data["X"][rows] if X is None else X, data["y"][rows], data["subject"][rows],
                                     extra)


def logits_of(model, ds, device, neutral: bool = False):
    """Logits for every row of ds, in order (batches of 256, as train.predict)."""
    import torch

    from eegproj.train import forward, make_batches
    model.eval()
    model.neutral = neutral
    outs = []
    with torch.no_grad():
        for batch in make_batches(ds, 256, device):
            outs.append(forward(model, batch))
    model.neutral = False
    return torch.cat(outs)


def score_test(model, data: dict, fold, device, conditioning: bool) -> pd.DataFrame:
    """Per scored test trial: label, decision value and prediction with the person's own memory; for a conditioned
    model also the controls (module docstring)."""
    import torch

    from eegproj.train import TrialDataset
    L, te_rows, pos = data["L"], data["te_rows"], data["pos"]
    te = dataset(data, te_rows)
    lo = logits_of(model, te, device)
    cols = {"subject": te.subject, "trial": pos[te_rows] + 1, "y": te.y, "d": lo[:, 1] - lo[:, 0],
            "pred": lo.argmax(1)}
    if conditioning:
        n_first = data["n_tr"] + data["n_va"]
        order = sorted(fold.test)
        donor = {a: order[(i + 1) % len(order)] for i, a in enumerate(order)}
        rec_of = {int(s): n_first + i for i, s in enumerate(data["people"][n_first:])}
        donor_rec = torch.as_tensor([rec_of[donor[int(s)]] for s in te.subject.tolist()], device=device)
        lo_sw = logits_of(model, dataset(data, te_rows, mem_row=donor_rec * L + pos[te_rows]), device)
        lo_ne = logits_of(model, te, device, neutral=True)
        n_sc = L - N_REF                                              # scored trials per person, in order
        sub = np.concatenate([i * n_sc + derangement(n_sc, np.random.default_rng([4247, int(s)]))
                              for i, s in enumerate(data["people"][n_first:])])
        sub_t = torch.as_tensor(sub, device=device)
        lo_sub = logits_of(model, dataset(data, te_rows, X=te.X[sub_t]), device)
        lo_zero = logits_of(model, dataset(data, te_rows, X=torch.zeros_like(te.X)), device)
        cols.update({"donor": torch.as_tensor([donor[int(s)] for s in te.subject.tolist()]),
                     "pred_swap": lo_sw.argmax(1), "d_neutral": lo_ne[:, 1] - lo_ne[:, 0],
                     "pred_neutral": lo_ne.argmax(1), "sub_trial": (pos[te_rows] + 1)[sub_t],
                     "pred_sub": lo_sub.argmax(1), "pred_sub_base": lo.argmax(1)[sub_t],
                     "pred_zero": lo_zero.argmax(1)})
    return pd.DataFrame({k: v.detach().cpu().numpy() for k, v in cols.items()})


def per_subject(df: pd.DataFrame, extra: dict) -> pd.DataFrame:
    rows = []
    for u, g in df.groupby("subject", sort=True):
        r = {**extra, "subject": int(u), "acc": float((g.pred == g.y).mean()), "n_trials": int(len(g))}
        for col, name in (("pred_swap", "acc_swap"), ("pred_neutral", "acc_neutral"), ("pred_sub", "acc_sub"),
                          ("pred_sub_base", "acc_sub_base"), ("pred_zero", "acc_zero")):
            if col in g:
                r[name] = float((g[col] == g.y).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def train_v3(arm: str, fold_name: str, seed: int, l_freq: float, out: Path, cache_dir: str = "cache",
             epochs: int | None = None, hp: dict | None = None):
    """hp: hyperparameter overrides (eegproj.train.split_hp; scripts/hp_search.py). None: the pre-registered run."""
    import torch

    from eegproj.checkpoint import save_checkpoint
    from eegproj.data import PreprocConfig
    from eegproj.folds import ALL_SUBJECTS, dev_folds
    from eegproj.models import build_model
    from eegproj.models.adapt3 import MemoryBank, count_parameters_v3
    from eegproj.train import TrainConfig, TrialDataset, fit, get_device, split_hp

    train_kw, bb_kw = split_hp(hp)
    if epochs is not None:
        train_kw = {**train_kw, "epochs": epochs}
    t_start = time.time()
    out = Path(out)
    if l_freq != 5.0:
        raise SystemExit(f"Adapt v3 is pre-registered at l_freq 5.0; got {l_freq}")
    if arm not in ARMS and arm not in PLAIN:
        raise SystemExit(f"unknown arm {arm}; arms are {ARMS + tuple(PLAIN)}")
    plain = arm in PLAIN                           # plain-input batch: the base arm with no whitening
    base = PLAIN.get(arm, arm)
    pre = PreprocConfig(l_freq=l_freq)
    fold = {f.name: f for f in dev_folds(ALL_SUBJECTS, n_val=5)}[fold_name]
    conditioning = base != "v3_off"
    device = get_device()
    data = build(base, fold, pre, device, cache_dir, plain=plain)
    L, n_tr = data["L"], data["n_tr"]
    tr = TrialDataset.from_tensors(data["X"][: n_tr * L], data["y"][: n_tr * L], data["subject"][: n_tr * L],
                                   {"row": data["tr_rows"]})
    va = dataset(data, data["va_rows"])

    torch.manual_seed(seed)
    model_kw = {"n_chans": int(data["X"].shape[1]), "n_times": int(data["X"].shape[2]), "sfreq": pre.sfreq,
                "conditioning": conditioning, **bb_kw}
    model = build_model("adapt3", **model_kw)
    if conditioning:
        model.attach_bank(MemoryBank(data["X"], L, train_recs=range(n_tr), seed=seed))
    n_params = count_parameters_v3(model)
    cfg = TrainConfig(seed=seed, **train_kw)
    print(f"{arm} {fold_name} seed {seed}: {len(tr)} training trials, {len(va)} validation trials (21-{L}), "
          f"val {fold.val}, test {fold.test}, l_freq {l_freq}, {cfg}, on {device}, parameters {n_params}", flush=True)
    t0 = time.time()
    model, info = fit(model, tr, va, cfg, device)
    t_fit = time.time() - t0
    model.refresh_eval()                           # the tables must match the restored best weights

    lo_va = logits_of(model, va, device)
    val_again = float((lo_va.argmax(1) == va.y).cpu().numpy().mean())      # float64, as train.fit computes it
    df = score_test(model, data, fold, device, conditioning)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "preds.csv.gz", index=False)
    ps = per_subject(df, {"arm": arm, "seed": seed, "fold": fold_name})
    ps["best_epoch"], ps["val_acc"] = info["best"]["epoch"], info["best"]["val_acc"]
    ps.to_csv(out / "per_subject.csv", index=False)
    save_checkpoint(out / "ckpt.pt", model, data["scaler"], {
        "model": "adapt3", "model_kw": model_kw, "fold": fold_name, "repeat": 0, "seed": seed, "arm": arm,
        "train": fold.train, "val": fold.val, "test": fold.test, "preproc": pre.__dict__, "best": info["best"],
        "band": arm == "v3_band", "n_ref_trials": N_REF, "scored_trials": f"21-{L}", "plain": plain,
        "train_whitening": "none" if plain else "all trials of the session",
        "test_whitening": "none" if plain else "first 20, then running"})
    (out / "history.json").write_text(json.dumps(info["history"]))

    checks = {"val_acc_recomputed": val_again,
              "val_reproduced": bool(abs(val_again - info["best"]["val_acc"]) < 1e-12)}
    b_hist = (A_JOBS if plain else B_JOBS) / f"{fold_name}_seed{seed}" / "history.json"
    default_hp = not (set(hp or {}) - {"train_eval_stride"})       # only logging differs from the stored runs
    if base == "v3_off" and b_hist.exists() and default_hp:   # same data, model and seed as arm B (plain_off: A)
        hb = [h["train_loss"] for h in json.loads(b_hist.read_text())]
        hv = [h["train_loss"] for h in info["history"]]
        n = min(len(hb), len(hv)) if epochs is None else 1          # a short run has another learning-rate schedule
        checks.update({"b_epochs_compared": n, "b_epochs_equal": int(sum(a == b for a, b in zip(hb[:n], hv[:n]))),
                       "b_max_abs_diff": float(max(abs(a - b) for a, b in zip(hb[:n], hv[:n])))})
    levers = {}
    if conditioning:
        with torch.no_grad():
            scale, shift, ls = model.levers(model.bank.pooled[data["te_rows"]])
        levers = {"abs_log_scale_mean": float(scale.log().abs().mean()), "abs_shift_mean": float(shift.abs().mean()),
                  "abs_logit_shift_diff_mean": float((ls[:, 1] - ls[:, 0]).abs().mean()),
                  "head_film_norm": float(model.head_film.weight.detach().norm()),
                  "head_logit_norm": float(model.head_logit.weight.detach().norm())}
    result = {"arm": arm, "fold": fold_name, "seed": seed, "l_freq": l_freq, "best": info["best"],
              "epochs_run": len(info["history"]), "test_acc": float(ps.acc.mean()),
              **{k: float(ps[k].mean()) for k in ("acc_swap", "acc_neutral", "acc_sub", "acc_sub_base", "acc_zero")
                 if k in ps},
              "checks": checks, "levers": levers, "parameters": n_params, "fit_s": t_fit,
              "wall_s": time.time() - t_start, "train_config": cfg.__dict__, "hp": dict(hp or {}),
              "gpu_max_mem_mb": (torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None)}
    tmp = out / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, out / "result.json")                  # written last: its presence means the job is done
    print(f"  -> test acc {result['test_acc']:.4f} (best epoch {info['best']['epoch']}, {result['epochs_run']} "
          f"epochs, fit {t_fit:.0f} s, checks {checks})", flush=True)
    return result


def smoke(arm: str, fold_name: str, seed: int, epochs: int, out: Path):
    """A short run for run time and memory only. Accuracies are not printed."""
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        r = train_v3(arm, fold_name, seed, 5.0, out, epochs=epochs)
    print(f"{arm} {fold_name} seed {seed}: {r['epochs_run']} epochs, fit {r['fit_s']:.1f} s "
          f"({r['fit_s'] / r['epochs_run']:.2f} s per epoch), wall {r['wall_s']:.1f} s, "
          f"GPU peak {r['gpu_max_mem_mb']} MB, checks {({k: v for k, v in r['checks'].items() if k != 'val_acc_recomputed'})}")


def recheck(arm: str, fold_name: str, seed: int):
    """Reload a checkpoint, rebuild only the validation and test people, and compare with the stored predictions."""
    import torch

    from eegproj.checkpoint import load_checkpoint
    from eegproj.data import PreprocConfig
    from eegproj.folds import ALL_SUBJECTS, dev_folds
    from eegproj.models.adapt3 import MemoryBank
    from eegproj.train import get_device
    device = get_device()
    d = JOBS / arm / f"{fold_name}_seed{seed}"
    model, scaler, meta = load_checkpoint(d / "ckpt.pt", device)
    fold = {f.name: f for f in dev_folds(ALL_SUBJECTS, n_val=5)}[fold_name]
    assert meta["test"] == fold.test and meta["arm"] == arm
    data = build(arm, fold, PreprocConfig(l_freq=5.0), device, scaler=scaler, with_train=False)
    if model.conditioning:
        model.attach_bank(MemoryBank(data["X"], data["L"]))
        model.refresh_eval()
    new = score_test(model, data, fold, device, model.conditioning)
    old = pd.read_csv(d / "preds.csv.gz")
    same = {c: int((new[c].values == old[c].values).sum()) for c in new.columns if c.startswith("pred")}
    print(f"{arm} {fold_name} seed {seed}: {len(new)} trials; predictions equal to the stored ones: {same}; "
          f"largest change of the decision value {float(np.abs(new.d.values - old.d.values).max()):.2e}")
    return same, len(new)


# comparisons (decision rule)

def load_all() -> pd.DataFrame:
    cols = ["seed", "fold", "subject", "acc", "label"]
    rows = []
    for f in FOLDS:
        for s in SEEDS:
            ps = pd.read_csv(A_RESCORED / f"{f}_seed{s}" / "per_subject.csv")
            assert (ps.n_trials == 180).all()
            rows.append(ps.assign(label="A")[cols])
    ch = pd.read_csv(CHEAP / "per_subject_all.csv")
    ch = ch[ch.label == "Brun"]
    assert (ch.n_trials == 180).all() and len(ch) == 162
    rows.append(ch[cols])
    for arm in ARMS:
        for f in FOLDS:
            for s in SEEDS:
                d = JOBS / arm / f"{f}_seed{s}"
                if not (d / "result.json").exists():
                    raise SystemExit(f"missing finished job {d}")
                ps = pd.read_csv(d / "per_subject.csv")
                assert (ps.n_trials == 180).all(), d
                rows.append(ps.assign(label=arm)[cols])
                if arm != "v3_off":
                    for c, lab in (("acc_swap", "swap"), ("acc_neutral", "neutral"), ("acc_sub", "sub"),
                                   ("acc_sub_base", "sub_base"), ("acc_zero", "zero")):
                        rows.append(ps.assign(acc=ps[c], label=f"{arm}_{lab}")[cols])
    return pd.concat(rows, ignore_index=True)


def halves() -> pd.DataFrame:
    """Per person and label: accuracy on trials 21-100 (offline part) and 101-200 (online run), seed means."""
    rows = []
    ch = pd.concat([pd.read_csv(CHEAP / f"preds_{f}.csv.gz") for f in FOLDS], ignore_index=True)
    ch = ch[ch.label.isin(["A", "Brun"])]
    rows.append(ch[["label", "seed", "subject", "trial", "y", "pred"]])
    for arm in ARMS:
        for f in FOLDS:
            for s in SEEDS:
                p = pd.read_csv(JOBS / arm / f"{f}_seed{s}" / "preds.csv.gz")
                rows.append(p[["subject", "trial", "y", "pred"]].assign(label=arm, seed=s))
    pr = pd.concat(rows, ignore_index=True)
    pr["ok"] = pr.y == pr.pred
    pr["half"] = np.where(pr.trial <= 100, "21-100", "101-200")
    h = pr.groupby(["label", "half", "subject", "seed"]).ok.mean().groupby(["label", "half", "subject"]).mean()
    return h.unstack("label") * 100


def compare():
    from scripts.adapt_v2_compare import arms_table, hierarchical, person_table
    from scripts.adapt_v1_compare import compare as rule
    from scripts.eval_checks import crossed_seed_ci
    out = OUT / "compare"
    out.mkdir(parents=True, exist_ok=True)
    df = load_all()
    df.to_csv(out / "per_subject_all.csv", index=False)
    labels = ["A", "Brun", "v3_off", "v3", "v3_band", "v3_swap", "v3_neutral", "v3_band_swap", "v3_band_neutral"]
    t = person_table(df)
    assert len(t) == 54 and t[labels].notna().all().all()
    t.to_csv(out / "per_person_seedmean.csv")
    at = arms_table(df, t, labels)
    at.to_csv(out / "arms_table.csv", index=False)
    t_seed = {lab: df[df.label == lab].pivot_table(index="subject", columns="seed", values="acc") for lab in labels}
    comps = []
    for kind, pairs in (("primary", PRIMARY), ("secondary", SECONDARY), ("control", CONTROLS)):
        for a, b in pairs:
            c = rule(t, a, b)                              # fresh rng(0) per comparison, ties rounded
            c["kind"] = kind
            c["hier_ci"] = hierarchical(df, a, b)
            c["crossed_seed_ci"] = crossed_seed_ci(t_seed, a, b, t["fold"])
            c["per_seed"] = [float(x) for x in ((t_seed[a] - t_seed[b]).mean() * 100).values]
            comps.append(c)
    cp = pd.DataFrame(comps)
    cp.to_csv(out / "comparisons.csv", index=False)
    # leak control and zero-signal probe
    leak = []
    for arm in ("v3", "v3_band"):
        d = (t[f"{arm}_sub"] - t[f"{arm}_sub_base"]).values * 100
        rng = np.random.default_rng(0)
        bt = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10_000)])
        leak.append({"arm": arm, "acc_sub": float(t[f"{arm}_sub"].mean() * 100),
                     "acc_sub_base": float(t[f"{arm}_sub_base"].mean() * 100), "excess_pts": float(d.mean()),
                     "ci_lo": float(np.percentile(bt, 2.5)), "ci_hi": float(np.percentile(bt, 97.5)),
                     "passes": bool(abs(d.mean()) <= LEAK_PASS), "acc_zero": float(t[f"{arm}_zero"].mean() * 100)})
    lk = pd.DataFrame(leak)
    lk.to_csv(out / "leak_control.csv", index=False)
    # exploratory: offline part and online run
    hp = halves()
    hv = []
    for a, b in PRIMARY + SECONDARY:
        for half in ("21-100", "101-200"):
            d = (hp.loc[half][a] - hp.loc[half][b]).values
            rng = np.random.default_rng(0)
            bt = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10_000)])
            hv.append({"comparison": f"{a} vs {b}", "trials": half, "acc_a": float(hp.loc[half][a].mean()),
                       "acc_b": float(hp.loc[half][b].mean()), "mean": float(d.mean()),
                       "ci_lo": float(np.percentile(bt, 2.5)), "ci_hi": float(np.percentile(bt, 97.5))})
    hd = pd.DataFrame(hv)
    hd.to_csv(out / "halves.csv", index=False)
    # runs and build checks
    runs = []
    for arm in ARMS:
        for f in FOLDS:
            for s in SEEDS:
                r = json.loads((JOBS / arm / f"{f}_seed{s}" / "result.json").read_text())
                runs.append({"arm": arm, "fold": f, "seed": s, "epochs": r["epochs_run"],
                             "best_epoch": r["best"]["epoch"], "val_acc": r["best"]["val_acc"], "fit_s": r["fit_s"],
                             "params": r["parameters"]["total"], **r["checks"], **r["levers"]})
    rd = pd.DataFrame(runs)
    rd.to_csv(out / "runs.csv", index=False)
    (out / "report.json").write_text(json.dumps({
        "arms": at.to_dict("records"), "comparisons": comps, "leak_control": leak, "halves": hv,
        "runs": rd.groupby("arm").mean(numeric_only=True).to_dict("index"),
        "val_reproduced": int(rd.val_reproduced.sum()), "n_runs": len(rd)}, indent=1))
    pd.set_option("display.width", 250)
    print(at[["arm", "mean", "median", "sd_people", "below_70", "seed0", "seed1", "seed2", "seed_sd"] + FOLDS]
          .round(2).to_string(index=False))
    print()
    cols = ["kind", "comparison", "mean_diff_pts", "ci_lo", "ci_hi", "verdict", "people_higher", "people_lower",
            "people_equal", "fold_mean_diff_pts", "fold_t_ci_lo", "fold_t_ci_hi", "folds_favouring", "hier_ci",
            "crossed_seed_ci", "per_seed"]
    print(cp[cols].round(3).to_string(index=False))
    print()
    print(lk.round(3).to_string(index=False))
    print()
    print(hd.round(2).to_string(index=False))
    print()
    print(f"validation accuracy reproduced after restoring the best weights: {int(rd.val_reproduced.sum())} of "
          f"{len(rd)} runs")
    off = rd[rd.arm == "v3_off"]
    if "b_epochs_compared" in off:
        print(f"v3_off training loss against arm B's stored history: {int(off.b_epochs_equal.sum())} of "
              f"{int(off.b_epochs_compared.sum())} epochs equal; largest difference {off.b_max_abs_diff.max():.3g}")
    show = [c for c in ("epochs", "best_epoch", "val_acc", "fit_s", "abs_log_scale_mean", "abs_shift_mean",
                        "abs_logit_shift_diff_mean") if c in rd]
    print(rd.groupby("arm", sort=False)[show].mean().round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("smoke", "recheck"):
        p = sub.add_parser(name)
        p.add_argument("--arm", choices=ARMS, required=True)
        p.add_argument("--fold", required=True)
        p.add_argument("--seed", type=int, required=True)
        if name == "smoke":
            p.add_argument("--epochs", type=int, default=3)
            p.add_argument("--out", required=True)
    sub.add_parser("compare")
    args = ap.parse_args()
    if args.cmd == "smoke":
        smoke(args.arm, args.fold, args.seed, args.epochs, Path(args.out))
    elif args.cmd == "recheck":
        recheck(args.arm, args.fold, args.seed)
    else:
        compare()


if __name__ == "__main__":
    main()
