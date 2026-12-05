"""Dial-conditioned Adapt. Pre-registered.

    python -m scripts.adapt_m measure         # dials of all 54 people x 2 sessions -> results/dial_adapt/dials.csv
    python -m scripts.adapt_m reliability     # split-half and between-session -> results/dial_adapt/reliability.*
    python -m scripts.adapt_m simulate        # oracle fake people -> cache/dialoracle/
    python -m scripts.run_jobs run --name dial_adapt --jobs <csv> --l-freq 5.0 --parallel 3
        arms: dial (arm T, real people, dev folds) and oracle_plain / oracle_true / oracle_shuffled (fold "fakes")
    python -m scripts.adapt_m compare         # T vs A, T own vs swapped / average -> results/dial_adapt/compare/
    python -m scripts.adapt_m oracle_report   # oracle comparisons and accuracy along each dial -> .../oracle/
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/dial_adapt")
DIALS_CSV = OUT / "dials.csv"
ORACLE = Path("cache/dialoracle")
FOLDS = [f"dev{k}" for k in range(6)]
SEEDS = (0, 1, 2)
N_CH = 26
PCOLS = [f"p{c:02d}" for c in range(N_CH)]
N_REF = 20                                          # real people are scored on trials 21-200
ORACLE_SPLITS = {"train": (10_000, 200), "val": (20_000, 20), "test": (30_000, 60)}   # (person-seed base, n)
ORACLE_TRIALS = 200
SIM_DIALS = ["mu_freq", "erd_depth", "erd_onset", "noise_slope", "gain_sd", "mu_uv"]   # randomised for fakes


# dials of real people

def measure():
    from eegproj.data import PreprocConfig, load_subject
    from eegproj.dials import WINDOW_S, rest_dials, window_starts
    from eegproj.folds import ALL_SUBJECTS
    if DIALS_CSV.exists():
        raise SystemExit(f"{DIALS_CSV} exists; never overwritten")
    OUT.mkdir(parents=True, exist_ok=True)
    pre = PreprocConfig(l_freq=0.5)                 # dials from the 0.5 Hz cache (specparam breaks at 5 Hz)
    rows, t0 = [], time.time()
    for s in ALL_SUBJECTS:
        d = load_subject(s, pre, "cache")
        for sess in ("1", "2"):
            rest = d[sess]["rest"]
            n30 = int(30 * pre.sfreq)
            assert rest.shape == (N_CH, 2 * n30), rest.shape
            parts = {"full": rest, "h1": rest[:, :n30], "h2": rest[:, n30:]}
            if sess == "1":                         # training people's windows (session 1 only)
                w = int(WINDOW_S * pre.sfreq)
                parts.update({f"w{k:02d}": rest[:, a:a + w] for k, a in enumerate(window_starts(rest.shape[1]))})
            for part, r in parts.items():
                m = rest_dials(r, pre.sfreq)
                rows.append({"subject": int(s), "session": sess, "part": part,
                             **{k: m[k] for k in ("mu_freq", "mu_height", "noise_slope", "peak_found")},
                             **dict(zip(PCOLS, m["power"]))})
        del d
    pd.DataFrame(rows).to_csv(DIALS_CSV, index=False)
    print(f"{len(rows)} recordings measured in {time.time() - t0:.0f} s -> {DIALS_CSV}")


def load_dials() -> dict:
    """{(subject, session, part): {"mu_freq", "mu_height", "noise_slope", "peak_found", "power" (C,)}}."""
    df = pd.read_csv(DIALS_CSV, dtype={"session": str})
    out = {}
    for r in df.itertuples(index=False):
        d = r._asdict()
        out[(int(d["subject"]), d["session"], d["part"])] = {
            "mu_freq": d["mu_freq"], "mu_height": d["mu_height"], "noise_slope": d["noise_slope"],
            "peak_found": d["peak_found"], "power": np.array([d[c] for c in PCOLS], dtype=np.float64)}
    return out


def _corr(a, b):
    from scipy import stats
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return np.nan, np.nan, int(ok.sum())
    return float(stats.pearsonr(a[ok], b[ok])[0]), float(stats.spearmanr(a[ok], b[ok])[0]), int(ok.sum())


def reliability():
    df = pd.read_csv(DIALS_CSV, dtype={"session": str})
    piv = {part: df[df.part == part].set_index(["subject", "session"]) for part in ("full", "h1", "h2")}
    rows = []
    pairs = [("split-half s1", ("h1", "1"), ("h2", "1")), ("split-half s2", ("h1", "2"), ("h2", "2")),
             ("between sessions", ("full", "1"), ("full", "2"))]
    subjects = sorted(df.subject.unique())
    for name, (pa, sa), (pb, sb) in pairs:
        A = piv[pa].xs(sa, level="session").loc[subjects]
        B = piv[pb].xs(sb, level="session").loc[subjects]
        for dial in ("mu_freq", "mu_height", "noise_slope"):
            r, rho, n = _corr(A[dial].values, B[dial].values)
            rows.append({"pair": name, "dial": dial, "pearson": r, "spearman": rho, "n": n})
        agree = float((A.peak_found.values == B.peak_found.values).mean())
        rows.append({"pair": name, "dial": "peak_found", "pearson": _corr(A.peak_found.values.astype(float),
                     B.peak_found.values.astype(float))[0], "spearman": np.nan, "n": len(subjects),
                     "agreement": agree, "rate_a": float(A.peak_found.mean()), "rate_b": float(B.peak_found.mean())})
        rs = [_corr(A[c].values, B[c].values)[0] for c in PCOLS]
        rhos = [_corr(A[c].values, B[c].values)[1] for c in PCOLS]
        rows.append({"pair": name, "dial": "power (per electrode)", "pearson": float(np.median(rs)),
                     "spearman": float(np.median(rhos)), "n": len(subjects), "pearson_min": float(np.min(rs)),
                     "pearson_max": float(np.max(rs))})
        # each person's power profile across electrodes, minus the electrode means: does the pattern repeat?
        ca, cb = A[PCOLS].values - A[PCOLS].values.mean(0), B[PCOLS].values - B[PCOLS].values.mean(0)
        prof = [np.corrcoef(x, y)[0, 1] for x, y in zip(ca, cb)]
        rows.append({"pair": name, "dial": "power profile (within person)", "pearson": float(np.median(prof)),
                     "spearman": np.nan, "n": len(subjects)})
    # training windows (20 s) against the full session-1 recording, averaged over the 41 windows
    full1 = piv["full"].xs("1", level="session").loc[subjects]
    win = df[(df.session == "1") & df.part.str.startswith("w")]
    for dial in ("mu_freq", "mu_height", "noise_slope"):
        rs = []
        for part, g in win.groupby("part"):
            rs.append(_corr(g.set_index("subject").loc[subjects, dial].values, full1[dial].values)[0])
        rows.append({"pair": "20 s window vs full (s1)", "dial": dial, "pearson": float(np.nanmean(rs)),
                     "spearman": np.nan, "n": len(subjects)})
    rows.append({"pair": "20 s window vs full (s1)", "dial": "peak_found", "pearson": np.nan, "spearman": np.nan,
                 "n": len(subjects), "rate_a": float(win.peak_found.mean())})
    rp = []
    for part, g in win.groupby("part"):
        gg = g.set_index("subject").loc[subjects]
        rp.append(np.median([_corr(gg[c].values, full1[c].values)[0] for c in PCOLS]))
    rows.append({"pair": "20 s window vs full (s1)", "dial": "power (per electrode)", "pearson": float(np.mean(rp)),
                 "spearman": np.nan, "n": len(subjects)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "reliability.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))
    full = df[df.part == "full"]
    print("\npeak found (full recordings): session 1 {:.0%}, session 2 {:.0%}".format(
        full[full.session == "1"].peak_found.mean(), full[full.session == "2"].peak_found.mean()))
    print(full.groupby("session")[["mu_freq", "mu_height", "noise_slope"]].describe().T.round(3).to_string())


# arm T (real people)

def _std_rows(D, people, session, part):
    return [D[(s, session, part)] for s in people]


def train_dial(fold_name: str, seed: int, l_freq: float, out: Path, cache_dir: str = "cache"):
    """Arm T: EEGNet input pipeline and training exactly as arm `real` (scripts/run_jobs.train_one), plus the dial
    conditioning. Test people scored on trials 21-200 (per_subject.csv); all 200 also stored."""
    import torch

    from eegproj.checkpoint import save_checkpoint
    from eegproj.data import PreprocConfig, load_subject
    from eegproj.dials import DialStandardiser
    from eegproj.folds import ALL_SUBJECTS, ChannelScaler, dev_folds
    from eegproj.models import build_model
    from eegproj.models.dial_adapt import DialTable, count_parameters_dial
    from eegproj.train import TrainConfig, TrialDataset, fit, get_device, make_batches, predict

    t_start = time.time()
    out = Path(out)
    if l_freq != 5.0:
        raise SystemExit(f"arm T is pre-registered at l_freq 5.0; got {l_freq}")
    pre = PreprocConfig(l_freq=l_freq)
    fold = {f.name: f for f in dev_folds(ALL_SUBJECTS, n_val=5)}[fold_name]
    D = load_dials()

    def stack(people, session):                                                   # as train_one, arm real
        Xs, ys, ss, ts = [], [], [], []
        for s in people:
            d = load_subject(s, pre, cache_dir)[session]
            Xs.append(d["X"]); ys.append(d["y"]); ss.append(np.full(len(d["y"]), s)); ts.append(np.arange(len(d["y"])))
            del d
        return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss), np.concatenate(ts)

    Xtr, ytr, str_, _ = stack(fold.train, "1")
    scaler = ChannelScaler().fit(Xtr)
    n_chans, n_times = Xtr.shape[1:]
    tr = TrialDataset(scaler.transform(Xtr), ytr, str_)
    del Xtr
    Xva, yva, sva, _ = stack(fold.val, "2")
    Xte, yte, ste, tte = stack(fold.test, "2")
    n_per = np.bincount(ste)[list(fold.test)]                  # 200 on real data (compare checks 180 scored)
    assert (n_per == n_per[0]).all() and n_per[0] > N_REF
    va = TrialDataset(scaler.transform(Xva), yva, sva)
    te = TrialDataset(scaler.transform(Xte), yte, ste)
    del Xva, Xte
    device = get_device()

    std = DialStandardiser().fit(_std_rows(D, fold.train, "1", "full"))
    fixed = {s: std.transform(D[(s, "2", "full")]) for s in fold.val + fold.test}
    n_win = sum(1 for k in D if k[0] == fold.train[0] and k[1] == "1" and k[2].startswith("w"))
    windows = {}
    for s in fold.train:
        g, p = zip(*[std.transform(D[(s, "1", f"w{k:02d}")]) for k in range(n_win)])
        windows[s] = (np.stack(g), np.stack(p))

    torch.manual_seed(seed)
    model_kw = {"n_chans": n_chans, "n_times": n_times, "sfreq": pre.sfreq}
    model = build_model("dial_adapt", **model_kw)
    table = DialTable(fixed, windows, device=device, seed=seed)
    model.attach_dials(table)
    n_params = count_parameters_dial(model)
    cfg = TrainConfig(seed=seed)
    print(f"dial {fold_name} seed {seed}: {len(ytr)} training trials, val {fold.val}, test {fold.test}, l_freq "
          f"{l_freq}, {n_win} rest windows per training person, {cfg}, on {device}, parameters {n_params}", flush=True)
    t0 = time.time()
    model, info = fit(model, tr, va, cfg, device)
    t_fit = time.time() - t0

    def score(tag):
        p, y, s = predict(model, make_batches(te, 256, device), device)
        assert (y == yte).all() and (s == ste).all()
        keep = tte >= N_REF
        return [{"arm": tag, "seed": seed, "fold": fold_name, "subject": int(u),
                 "acc": float((p[keep & (s == u)] == y[keep & (s == u)]).mean()),
                 "n_trials": int((keep & (s == u)).sum()),
                 "acc_all200": float((p[s == u] == y[s == u]).mean())} for u in np.unique(s)]

    out.mkdir(parents=True, exist_ok=True)
    own = score("dial")
    order = sorted(fold.test)
    idx = torch.as_tensor(order, device=device)
    with torch.no_grad():                                  # how far the conditioning moves things (own dials)
        model.eval()
        gain, (st, ht), (ss, hs) = model.condition(*table.lookup(idx))
        cond = {"gain_abs_dev_median": float((gain - 1).abs().median()), "gain_abs_dev_max": float((gain - 1).abs().max()),
                "gain_sd_between_people": float(gain.std(dim=0).mean()),
                "film_t_scale_abs_dev_mean": float((st - 1).abs().mean()), "film_s_scale_abs_dev_mean": float((ss - 1).abs().mean()),
                "film_t_shift_abs_mean": float(ht.abs().mean()), "film_s_shift_abs_mean": float(hs.abs().mean()),
                "film_s_scale_sd_between_people": float(ss.std(dim=0).mean())}
    donor = {a: order[(i + 1) % len(order)] for i, a in enumerate(order)}
    didx = torch.as_tensor([donor[a] for a in order], device=device)
    old = table.set_rows(order, table.glob[didx].clone(), table.power[didx].clone())
    swapped = score("dial_swapped")
    for r in swapped:
        r["donor"] = donor[r["subject"]]
    table.set_rows(order, *old)
    avg_g, avg_p = (np.mean(v, axis=0) for v in zip(*[std.transform(D[(s, "1", "full")]) for s in fold.train]))
    old = table.set_rows(order, torch.as_tensor(avg_g, device=device).expand(len(order), -1).clone(),
                         torch.as_tensor(avg_p, dtype=torch.float32, device=device).expand(len(order), -1).clone())
    average = score("dial_average")
    table.set_rows(order, *old)
    assert [r["acc"] for r in score("dial")] == [r["acc"] for r in own]       # table restored

    save_checkpoint(out / "ckpt.pt", model, scaler, {
        "model": "dial_adapt", "model_kw": model_kw, "fold": fold_name, "repeat": 0, "seed": seed, "arm": "dial",
        "train": fold.train, "val": fold.val, "test": fold.test, "preproc": pre.__dict__, "best": info["best"],
        "dial_standardiser": std.state(), "rest_windows_per_person": n_win, "scored_trials": "21-200"})
    (out / "history.json").write_text(json.dumps(info["history"]))
    for name, rows in (("per_subject.csv", own), ("per_subject_swapped.csv", swapped),
                       ("per_subject_average.csv", average)):
        pd.DataFrame(rows).assign(best_epoch=info["best"]["epoch"], val_acc=info["best"]["val_acc"]).to_csv(
            out / name, index=False)
    result = {"arm": "dial", "fold": fold_name, "seed": seed, "l_freq": l_freq, "best": info["best"],
              "epochs_run": len(info["history"]), "test_acc": float(np.mean([r["acc"] for r in own])),
              "test_acc_swapped": float(np.mean([r["acc"] for r in swapped])),
              "test_acc_average": float(np.mean([r["acc"] for r in average])), "conditioning": cond,
              "parameters": n_params, "fit_s": t_fit, "wall_s": time.time() - t_start, "train_config": cfg.__dict__}
    tmp = out / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, out / "result.json")
    print(f"  -> trials 21-200: own {result['test_acc']:.4f}, swapped {result['test_acc_swapped']:.4f}, average "
          f"{result['test_acc_average']:.4f} (best epoch {info['best']['epoch']}, {result['epochs_run']} epochs, "
          f"fit {t_fit:.0f} s)", flush=True)


# oracle (fake people)

def simulate():
    from numpy.lib.format import open_memmap

    from eegproj.sim import MAIN_DIALS, build_head_model, sample_dials, simulate_person
    from scripts.adapt_v1_simulated import setup
    if (ORACLE / "fakes.csv").exists():
        raise SystemExit(f"{ORACLE} exists; never overwritten")
    ORACLE.mkdir(parents=True, exist_ok=True)
    pre, realism_for = setup(5.0)                       # frozen simulator: B2u + B1 (as the answer keys)
    head = build_head_model()
    rows, fid, t0 = [], 0, time.time()
    for split, (base, n) in ORACLE_SPLITS.items():
        X = None
        y = np.empty(n * ORACLE_TRIALS, np.int64)
        subj = np.empty(n * ORACLE_TRIALS, np.int64)
        for i in range(n):
            sid = base + i
            rng = np.random.default_rng(sid)
            dials = sample_dials(rng, only=MAIN_DIALS + ["mu_uv"])
            key, real, *ov = realism_for(sid, "dev0")
            assert not (ov and ov[0])
            p = simulate_person(dials, head, n_trials=ORACLE_TRIALS, rest_seconds=60.0, seed=rng, cfg=pre,
                                realism=real)
            if X is None:
                X = open_memmap(ORACLE / f"{split}_X.npy", "w+", np.float32, (n * ORACLE_TRIALS, *p["X"].shape[1:]))
            sl = slice(i * ORACLE_TRIALS, (i + 1) * ORACLE_TRIALS)
            X[sl], y[sl], subj[sl] = p["X"], p["y"], fid
            dd = dials.as_dict()
            rows.append({"split": split, "fake": fid, "person_seed": sid, "instance": key,
                         **{k: dd[k] for k in SIM_DIALS},
                         **{f"loggain{c:02d}": float(np.log(g)) for c, g in enumerate(p["gain"])}})
            fid += 1
        X.flush()
        del X
        np.save(ORACLE / f"{split}_y.npy", y)
        np.save(ORACLE / f"{split}_subject.npy", subj)
        print(f"{split}: {n} fake people ({time.time() - t0:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(ORACLE / "fakes.csv", index=False)
    (ORACLE / "meta.json").write_text(json.dumps({"preproc": pre.__dict__, "splits": ORACLE_SPLITS,
                                                  "trials": ORACLE_TRIALS, "instance_fold": "dev0",
                                                  "variant": "combo:common_fold_unitgain+filter_mne"}))


def true_dials(fakes: pd.DataFrame, train_mask: np.ndarray):
    """TRUE dials, standardised on the training fakes: glob (n, 4) = z(mu_freq, log10 mu_uv, noise_slope) + flag 1,
    power (n, C) = z(log electrode gain) per electrode."""
    G = np.column_stack([fakes.mu_freq, np.log10(fakes.mu_uv), fakes.noise_slope]).astype(np.float64)
    P = fakes[[f"loggain{c:02d}" for c in range(N_CH)]].values.astype(np.float64)
    g = (G - G[train_mask].mean(0)) / G[train_mask].std(0)
    p = (P - P[train_mask].mean(0)) / P[train_mask].std(0)
    return np.column_stack([g, np.ones(len(g))]).astype(np.float32), p.astype(np.float32)


def derangement(ids: np.ndarray, rng: np.random.Generator) -> dict:
    order = rng.permutation(ids)
    return {int(order[i]): int(order[(i + 1) % len(order)]) for i in range(len(order))}


def train_oracle(arm: str, seed: int, out: Path):
    import torch

    from eegproj.checkpoint import save_checkpoint
    from eegproj.folds import ChannelScaler
    from eegproj.models import build_model
    from eegproj.models.adapt import count_parameters
    from eegproj.models.dial_adapt import DialTable, count_parameters_dial
    from eegproj.train import TrainConfig, TrialDataset, fit, get_device, make_batches, predict

    t_start = time.time()
    out = Path(out)
    meta = json.loads((ORACLE / "meta.json").read_text())
    fakes = pd.read_csv(ORACLE / "fakes.csv")
    assert (fakes.fake.values == np.arange(len(fakes))).all()
    device = get_device()
    arrays = {sp: (np.load(ORACLE / f"{sp}_X.npy", mmap_mode="r"), np.load(ORACLE / f"{sp}_y.npy"),
                   np.load(ORACLE / f"{sp}_subject.npy")) for sp in ORACLE_SPLITS}
    Xtr = arrays["train"][0]
    s1, s2, n = np.zeros(Xtr.shape[1]), np.zeros(Xtr.shape[1]), 0      # ChannelScaler, in chunks (float64 sums)
    for a in range(0, len(Xtr), 2000):
        c = np.asarray(Xtr[a:a + 2000], dtype=np.float64)
        s1 += c.sum(axis=(0, 2)); s2 += (c ** 2).sum(axis=(0, 2)); n += c.shape[0] * c.shape[2]
    mean = s1 / n
    scaler = ChannelScaler()
    scaler.mean_ = mean.reshape(1, -1, 1).astype(np.float32)
    scaler.std_ = (np.sqrt(s2 / n - mean ** 2) + 1e-6).reshape(1, -1, 1).astype(np.float32)

    def on_device(sp):                  # scaled, straight onto the device in chunks (no full copy in host memory)
        X, y, s = arrays[sp]
        Xd = torch.empty(X.shape, dtype=torch.float32, device=device)
        for a in range(0, len(X), 2000):
            Xd[a:a + 2000] = torch.from_numpy(scaler.transform(np.asarray(X[a:a + 2000]))).to(device)
        return TrialDataset.from_tensors(Xd, torch.from_numpy(y), torch.from_numpy(s))

    tr, va, te = (on_device(sp) for sp in ("train", "val", "test"))
    n_chans, n_times = Xtr.shape[1:]
    torch.manual_seed(seed)
    model_kw = {"n_chans": n_chans, "n_times": n_times, "sfreq": meta["preproc"]["sfreq"]}
    extra_meta = {}
    if arm == "oracle_plain":
        model_name = "eegnet"
        model = build_model(model_name, **model_kw)
        n_params = count_parameters(model)
    else:
        model_name = "dial_adapt"
        model = build_model(model_name, **model_kw)
        g, p = true_dials(fakes, (fakes.split == "train").values)
        donor = {int(f): int(f) for f in fakes.fake}
        if arm == "oracle_shuffled":
            rng = np.random.default_rng([seed, 4245])
            for sp in ORACLE_SPLITS:
                donor.update(derangement(fakes.fake[fakes.split == sp].values, rng))
            assert all(donor[f] != f for f in donor)
        model.attach_dials(DialTable({f: (g[donor[f]], p[donor[f]]) for f in donor}, None, device=device, seed=seed))
        n_params = count_parameters_dial(model)
        extra_meta = {"donor": donor}
    cfg = TrainConfig(seed=seed)
    print(f"{arm} seed {seed}: {len(tr)} training trials ({ORACLE_SPLITS['train'][1]} fakes), val {len(va)}, "
          f"test {len(te)}, {cfg}, on {device}, parameters {n_params}", flush=True)
    t0 = time.time()
    model, info = fit(model, tr, va, cfg, device)
    t_fit = time.time() - t0
    p_, y_, s_ = predict(model, make_batches(te, 256, device), device)
    out.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out / "ckpt.pt", model, scaler, {
        "model": model_name, "model_kw": model_kw, "fold": "fakes", "repeat": 0, "seed": seed, "arm": arm,
        "train": [], "val": [], "test": [], "preproc": meta["preproc"], "best": info["best"], **extra_meta})
    (out / "history.json").write_text(json.dumps(info["history"]))
    test = fakes[fakes.split == "test"].set_index("fake")
    rows = [{"arm": arm, "seed": seed, "fake": int(u), "acc": float((p_[s_ == u] == y_[s_ == u]).mean()),
             "n_trials": int((s_ == u).sum()), **test.loc[int(u), SIM_DIALS].to_dict()} for u in np.unique(s_)]
    pd.DataFrame(rows).to_csv(out / "per_fake.csv", index=False)
    result = {"arm": arm, "fold": "fakes", "seed": seed, "best": info["best"], "epochs_run": len(info["history"]),
              "test_acc": float(np.mean([r["acc"] for r in rows])), "parameters": n_params, "fit_s": t_fit,
              "wall_s": time.time() - t_start, "train_config": cfg.__dict__}
    tmp = out / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, out / "result.json")
    print(f"  -> test acc {result['test_acc']:.4f} (best epoch {info['best']['epoch']}, {result['epochs_run']} "
          f"epochs, fit {t_fit:.0f} s)", flush=True)


# comparisons

JOBS = Path("results/jobs/dial_adapt")
A_RESCORED = Path("results/adapt_v2/rescored/real")


def compare_real():
    from scripts.adapt_v2_compare import arms_table, hierarchical, person_table
    from scripts.adapt_v1_compare import compare
    from scripts.eval_checks import crossed_seed_ci
    out = OUT / "compare"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in FOLDS:
        for s in SEEDS:
            d = JOBS / "dial" / f"{f}_seed{s}"
            if not (d / "result.json").exists():
                raise SystemExit(f"missing finished job {d}")
            for lab, fn in (("T", "per_subject.csv"), ("Tswap", "per_subject_swapped.csv"),
                            ("Tavg", "per_subject_average.csv")):
                ps = pd.read_csv(d / fn)
                assert (ps.n_trials == 180).all()
                rows.append(ps[["seed", "fold", "subject", "acc", "n_trials"]].assign(label=lab))
            a = pd.read_csv(A_RESCORED / f"{f}_seed{s}" / "per_subject.csv")
            assert (a.n_trials == 180).all()
            rows.append(a[["seed", "fold", "subject", "acc", "n_trials"]].assign(label="A"))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(out / "per_subject_all.csv", index=False)
    labels = ["A", "T", "Tswap", "Tavg"]
    t = person_table(df)
    assert len(t) == 54 and t[labels].notna().all().all()
    t.to_csv(out / "per_person_seedmean.csv")
    at = arms_table(df, t, labels)
    at.to_csv(out / "arms_table.csv", index=False)
    t_seed = {lab: df[df.label == lab].pivot_table(index="subject", columns="seed", values="acc") for lab in labels}
    comps = []
    for a, b in (("T", "A"), ("T", "Tswap"), ("T", "Tavg")):
        c = compare(t, a, b)
        c["hier_ci"] = hierarchical(df, a, b)
        c["crossed_seed_ci"] = crossed_seed_ci(t_seed, a, b, t["fold"])
        c["per_seed"] = [float(x) for x in ((t_seed[a] - t_seed[b]).mean() * 100).values]
        comps.append(c)
    cp = pd.DataFrame(comps)
    cp.to_csv(out / "comparisons.csv", index=False)
    runs = []
    for f in FOLDS:
        for s in SEEDS:
            r = json.loads((JOBS / "dial" / f"{f}_seed{s}" / "result.json").read_text())
            runs.append({"fold": f, "seed": s, "epochs": r["epochs_run"], "best_epoch": r["best"]["epoch"],
                         "val_acc": r["best"]["val_acc"], "fit_s": r["fit_s"], **r["conditioning"]})
    rd = pd.DataFrame(runs)
    rd.to_csv(out / "runs.csv", index=False)
    (out / "report.json").write_text(json.dumps({"arms": at.to_dict("records"), "comparisons": comps,
                                                  "runs_mean": rd.mean(numeric_only=True).to_dict()}, indent=1))
    pd.set_option("display.width", 250)
    print(at[["arm", "mean", "median", "sd_people", "below_70", "seed0", "seed1", "seed2"] + FOLDS].round(2)
          .to_string(index=False))
    print()
    cols = ["comparison", "mean_diff_pts", "ci_lo", "ci_hi", "verdict", "people_higher", "people_lower",
            "people_equal", "fold_mean_diff_pts", "fold_t_ci_lo", "fold_t_ci_hi", "folds_favouring", "hier_ci",
            "crossed_seed_ci", "per_seed"]
    print(cp[cols].round(3).to_string(index=False))
    print()
    print(rd.drop(columns=["fold", "seed"]).mean().round(4).to_string())


def compare_fakes(t: pd.DataFrame, a: str, b: str) -> dict:
    """The rule over the 60 test fakes: per-fake seed means, paired, bootstrap over fakes (10,000, seed 0)."""
    rng = np.random.default_rng(0)
    d = np.round((t[a] - t[b]).values * 100, 9)
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10_000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    m = float(d.mean())
    verdict = ("better" if (m >= 1.0 and lo > 0) else "worse" if (m <= -1.0 and hi < 0)
               else "no detectable difference")
    return {"comparison": f"{a} vs {b}", "n_fakes": len(d), "mean_diff_pts": m, "ci_lo": float(lo),
            "ci_hi": float(hi), "verdict": verdict, "fakes_higher": int((d > 0).sum()),
            "fakes_lower": int((d < 0).sum()), "fakes_equal": int((d == 0).sum())}


def oracle_report():
    out = OUT / "oracle"
    out.mkdir(parents=True, exist_ok=True)
    arms = {"plain": "oracle_plain", "true": "oracle_true", "shuffled": "oracle_shuffled"}
    rows = []
    for lab, arm in arms.items():
        for s in SEEDS:
            d = JOBS / arm / f"fakes_seed{s}"
            if not (d / "result.json").exists():
                raise SystemExit(f"missing finished job {d}")
            rows.append(pd.read_csv(d / "per_fake.csv").assign(label=lab))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(out / "per_fake_all.csv", index=False)
    t = df.groupby(["fake", "label"]).acc.mean().unstack("label")
    dials = df.groupby("fake")[SIM_DIALS].first()
    assert len(t) == 60 and t.notna().all().all()
    t.join(dials).to_csv(out / "per_fake_seedmean.csv")
    ts = {lab: df[df.label == lab].pivot_table(index="fake", columns="seed", values="acc") for lab in arms}
    comps = []
    for a, b in (("true", "plain"), ("true", "shuffled")):
        c = compare_fakes(t, a, b)
        c["per_seed"] = [float(x) for x in ((ts[a] - ts[b]).mean() * 100).values]
        comps.append(c)
    cp = pd.DataFrame(comps)
    cp.to_csv(out / "comparisons.csv", index=False)
    overall = pd.DataFrame({lab: {"mean": float(t[lab].mean() * 100), **{f"seed{s}": float(ts[lab][s].mean() * 100)
                                                                         for s in SEEDS}} for lab in arms}).T
    overall.to_csv(out / "overall.csv")
    along = []
    for dial in SIM_DIALS:
        q = pd.qcut(dials[dial], 5, labels=False)
        for b in range(5):
            idx = q[q == b].index
            along.append({"dial": dial, "quintile": b + 1, "lo": float(dials.loc[idx, dial].min()),
                          "hi": float(dials.loc[idx, dial].max()), "n": len(idx),
                          **{lab: float(t.loc[idx, lab].mean() * 100) for lab in arms},
                          "true_minus_plain": float((t.loc[idx, "true"] - t.loc[idx, "plain"]).mean() * 100),
                          "true_minus_shuffled": float((t.loc[idx, "true"] - t.loc[idx, "shuffled"]).mean() * 100)})
    al = pd.DataFrame(along)
    al.to_csv(out / "along_dials.csv", index=False)
    runs = []
    for lab, arm in arms.items():
        for s in SEEDS:
            r = json.loads((JOBS / arm / f"fakes_seed{s}" / "result.json").read_text())
            runs.append({"arm": lab, "seed": s, "epochs": r["epochs_run"], "best_epoch": r["best"]["epoch"],
                         "val_acc": r["best"]["val_acc"], "test_acc": r["test_acc"], "fit_s": r["fit_s"]})
    rd = pd.DataFrame(runs)
    rd.to_csv(out / "runs.csv", index=False)
    (out / "report.json").write_text(json.dumps({"overall": overall.to_dict("index"), "comparisons": comps,
                                                  "along": along}, indent=1))
    pd.set_option("display.width", 250)
    print(overall.round(2).to_string())
    print()
    print(cp.round(3).to_string(index=False))
    print()
    print(al.round(2).to_string(index=False))
    print()
    print(rd.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["measure", "reliability", "simulate", "compare", "oracle_report"])
    {"measure": measure, "reliability": reliability, "simulate": simulate, "compare": compare_real,
     "oracle_report": oracle_report}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
