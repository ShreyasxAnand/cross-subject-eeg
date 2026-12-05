"""Realism scorecard: fake people under one simulator variant, measured like real people (B0-B5, C).

Pre-registered. Real people are a fixed reference (all 54,
session 2; a diagnostic, nothing is set from it). Fake people: the 100 realism-check people (seeds
0-99, `sample_dials`), simulated from 1.5 s before the cue so the drop measures have a baseline; the
0.5-3.5 s part is byte-identical to the realism check. Where a variant needs a value from real data it
is fitted inside each dev fold on that fold's training people only (session 1), and fold k's network
scores the fake people made with fold k's value.

    python -m scripts.sim_scorecard real                            # once
    python -m scripts.sim_scorecard fake baseline --name B0_baseline
    python -m scripts.sim_scorecard compare B0_baseline B1_filter --target D_curv

Other frozen networks : `--ckpt DIR --root DIR` before the subcommand. The
real reference and the fake people then use that run's preprocessing (from its checkpoints), its accuracy
and `<root>/A1_real_bands`; everything is written under `<root>`. The defaults give the overnight run.

    python -m scripts.sim_scorecard --ckpt results/eegnet_dev_hp5 --root results/hp5 real
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from eegproj.data import PreprocConfig, load_subject
from eegproj.fake_eval import load_frozen
from eegproj.folds import ALL_SUBJECTS
from eegproj.sim import Dials, Realism, build_head_model, sample_dials, simulate_person
from eegproj.train import get_device
from scripts.sim_band_profile import BANDS, N_PERM, Shuffler, score_all
from scripts.sim_metrics import person_metrics

ROOT = Path("results/overnight")
REAL = ROOT / "scorecard_real"
CKPT = "results/eegnet_dev"
PRE = PreprocConfig()                       # the frozen networks' preprocessing (default run: the defaults)
LONG = PreprocConfig(tmin=-1.5, tmax=3.5)


def configure(ckpt: str, root: str):
    """Point the scorecard at another baseline run; its checkpoints' preprocessing is used for real and
    fake people. With the defaults (results/eegnet_dev, results/overnight) nothing changes."""
    global ROOT, REAL, CKPT, PRE, LONG
    from eegproj.checkpoint import load_checkpoint
    CKPT, ROOT = ckpt, Path(root)
    REAL = ROOT / "scorecard_real"
    PRE = PreprocConfig(**load_checkpoint(sorted(Path(ckpt).glob("ckpt/*.pt"))[0], "cpu")[2]["preproc"])
    LONG = replace(PRE, tmin=-1.5, tmax=3.5)
WIN = slice(500, 1250)                      # 0.5-3.5 s inside the -1.5-3.5 s trial
PROFILE_CONDS = [{"name": f"{b}|across", "band": b, "kind": "across", "group": None, "seg": None} for b in BANDS]


# Real reference

def real_reference():
    REAL.mkdir(parents=True, exist_ok=True)
    rows, pa, pl = [], [], []
    for s in ALL_SUBJECTS:
        d, dl = load_subject(s, PRE)["2"], load_subject(s, LONG)["2"]
        assert np.array_equal(d["y"], dl["y"])
        same = float(np.abs(dl["X"][:, :, WIN] - d["X"]).max())
        m, f, p_all, p_lap = person_metrics(d["X"], d["y"], dl["X"])
        rows.append({"person": s, "window_check_max_abs_uV": same, **m})
        pa.append(p_all)
        pl.append(p_lap)
    df = pd.DataFrame(rows)
    acc = pd.read_csv(Path(CKPT) / "per_subject.csv").set_index("subject")["acc"]
    a1 = pd.read_csv(ROOT / "A1_real_bands/per_condition.csv")
    a1 = a1.groupby(["person", "cond"])["acc"].mean().unstack("cond")
    df["acc"] = df.person.map(acc)
    df["acc_brain"] = df.person.map(a1["lt1|across"])          # eye-like < 1 Hz part shuffled away (A1)
    for b in BANDS:
        df[f"acc_{b}|across"] = df.person.map(a1[f"{b}|across"])
    df.to_csv(REAL / "people.csv", index=False)
    np.savez(REAL / "psd.npz", f=f, all=np.array(pa), lap=np.array(pl))
    print(df.describe().T.to_string())


# Variants (each pre-registered before it is run)

def _train_people(meta) -> list[int]:
    return list(meta["train"])


def fold_common_psd(frozen, base_dir: Path):
    """B2: per fold, each training person's channel-mean PSD (session 1 trials) minus the median
    channel-mean PSD of the baseline fake people, clipped at 0, on 1-40 Hz."""
    fb = np.load(ROOT / base_dir / "fake_common_mean_psd.npz")
    f, fake_med = fb["f"], fb["median"]
    out = {}
    for name, _, _, meta in frozen:
        spectra = []
        for s in _train_people(meta):
            X = load_subject(s, PRE)["1"]["X"].astype(np.float64)
            fr, p = signal.welch(X.mean(axis=1), 250.0, nperseg=750, axis=-1)
            spectra.append(p.mean(0))
        assert np.allclose(fr, f)
        keep = (f >= 1.0) & (f <= 40.0)
        out[name] = (_train_people(meta), [(f[keep], np.maximum(p[keep] - fake_med[keep], 0.0)) for p in spectra])
    return out


def fold_drop_values(frozen) -> dict:
    """B3 / B4: per fold, the training people's session-1 drop measures (pre-cue baseline)."""
    from scripts.sim_metrics import drop_measures
    out = {}
    cache = {}
    for name, _, _, meta in frozen:
        vals = []
        for s in _train_people(meta):
            if s not in cache:
                dl = load_subject(s, LONG)["1"]
                cache[s] = drop_measures(dl["X"], dl["y"])
            vals.append(cache[s])
        out[name] = pd.DataFrame(vals)
    return out


def variant_factory(variant: str, frozen, extra: dict):
    """Returns realism_for(i, fold_name) -> (key, Realism). Same key = same simulation."""
    if variant == "baseline":
        return lambda i, k: ("base", Realism())
    if variant == "filter_mne":
        return lambda i, k: ("mne", Realism(filter="mne"))
    if variant == "common_fold":
        fits = fold_common_psd(frozen, Path(extra["base"]))
        def r(i, k):
            people, psds = fits[k]
            j = int(np.random.default_rng([i, 777]).random() * len(people))   # same draw in every fold
            return (f"common-{k}-{people[j]}", Realism(common_psd=psds[j]))
        return r
    if variant == "common_fold_unitgain":
        base = variant_factory("common_fold", frozen, extra)
        def r(i, k):
            key, real = base(i, k)
            return (key + "-unit", replace(real, common_unit_gain=True))
        return r
    if variant == "ipsi_fold":
        vals = fold_drop_values(frozen)
        frac = {k: float(np.clip(v["ipsi"].median() / v["contra"].median(), 0.0, 1.0)) for k, v in vals.items()}
        extra["fitted_ipsi_fold"] = frac
        return lambda i, k: (f"ipsi-{frac[k]:.4f}", Realism(ipsi_frac=frac[k]))
    if variant == "trialvar_fold":
        levels = extra["levels"]                                  # {fold: level index}, from `fitlevels`
        extra["fitted_trialvar_fold"] = levels
        return lambda i, k: (f"tv-{levels[k]}", Realism(depth_cv=0.15 * levels[k], onset_sd=0.1 * levels[k]))
    if variant in ("onset_fold", "onset_fold_floor"):
        # onset_fold_floor (fake-training test): the same fit, but no dial below onset_floor(),
        # so no fake person's drop is under way at the cue (B5a gave 25% of fakes a dial of 0).
        lo = onset_floor() if variant == "onset_fold_floor" else 0.0
        cal = json.loads((ROOT / "B5_onset_calibration.json").read_text())
        grid, meas = np.array(cal["dial_grid"]), np.array(cal["measured_median_monotone"])
        onsets = {k: np.sort(v["onset"].dropna().values) for k, v in fold_drop_values(frozen).items()}
        extra[f"fitted_{variant}"] = {k: {"n": int(len(v)), "median": float(np.median(v))} for k, v in onsets.items()}
        def r(i, k):
            u = float(np.random.default_rng([i, 779]).random())     # same u in every fold
            target = float(np.quantile(onsets[k], u))                # a training person's measured onset
            dial = float(np.clip(np.interp(target, meas, grid), lo, 2.0))
            return (f"onset-{k}-{dial:.4f}", Realism(), {"erd_onset": dial})
        return r
    if variant == "mufreq_fold":
        from eegproj.measure import measure_person
        cache, freqs = {}, {}
        for name, _, _, meta in frozen:
            vals = []
            for s in _train_people(meta):
                if s not in cache:
                    cache[s] = measure_person(load_subject(s, PRE)["1"])["mu_freq"]   # session-1 rest, Laplacian peak
                vals.append(cache[s])
            freqs[name] = np.sort(np.array([v for v in vals if np.isfinite(v)]))
        extra["fitted_mufreq_fold"] = {k: {"n": int(len(v)), "median": float(np.median(v)),
                                           "below_10Hz": float(np.mean(v < 10))} for k, v in freqs.items()}
        def r(i, k):
            u = float(np.random.default_rng([i, 780]).random())     # same u in every fold
            f = float(np.clip(np.quantile(freqs[k], u), 8.0, 13.0))
            return (f"mufreq-{k}-{f:.4f}", Realism(), {"mu_freq": f})
        return r
    if variant.startswith("combo:"):
        parts = variant.split(":", 1)[1].split("+")
        makers = [variant_factory(p, frozen, extra) for p in parts]
        def r(i, k):
            keys, fields, over = [], {}, {}
            for mk in makers:
                key, real, *ov = mk(i, k)
                if ov:
                    over.update(ov[0])
                keys.append(key)
                for name in ("filter", "common_psd", "depth_cv", "onset_sd", "ipsi_frac", "common_unit_gain"):
                    v = getattr(real, name)
                    if (name == "filter" and v != "butter") or (name == "common_psd" and v is not None) or \
                            (name == "common_unit_gain" and v) or \
                            (name not in ("filter", "common_psd", "common_unit_gain") and v != 0):
                        fields[name] = v
            return ("|".join(keys), Realism(**fields), over)
        return r
    raise ValueError(variant)


def onset_floor(erd_ramp: float = Dials().erd_ramp, frac: float = 0.12) -> float:
    """Smallest onset dial (s, rounded up to 0.01) at which a fake person's drop is less than `frac`
    complete at the cue, given sim.py's logistic ramp (k = 4 / erd_ramp). Simulator-only, not fitted to
    data. With the fixed 0.5 s ramp: 0.25 s (11.9% complete at the cue)."""
    k = 4.0 / max(erd_ramp, 1e-3)
    return float(np.ceil(100.0 * np.log((1.0 - frac) / frac) / k) / 100.0)


TV_LEVELS = [0, 1, 2, 3, 4]                 # level L: depth_cv = 0.15 L, onset_sd = 0.1 L s


def fit_trialvar_levels(n: int = 100) -> dict:
    """B3 per-fold fit: the level whose median fake sd_ratio is closest to the median sd_ratio of the
    fold's training people (session 1). Fake medians come from the 100 realism people at each level."""
    from scripts.sim_metrics import drop_measures
    frozen = load_frozen(CKPT, "cpu")
    pre = PreprocConfig(**frozen[0][3]["preproc"])
    long_pre = replace(pre, tmin=LONG.tmin, tmax=LONG.tmax)
    head = build_head_model()
    fake = {}
    for L in TV_LEVELS:
        vals = []
        for i in range(n):
            rng = np.random.default_rng(i)
            dials = sample_dials(rng)
            p = simulate_person(dials, head, n_trials=200, rest_seconds=0.0, seed=rng, cfg=long_pre,
                                realism=Realism(depth_cv=0.15 * L, onset_sd=0.1 * L))
            vals.append(drop_measures(p["X"], p["y"])["sd_ratio"])
        fake[L] = float(np.median(vals))
        print(f"level {L}: fake median sd_ratio {fake[L]:.3f}", flush=True)
    real = {k: float(v["sd_ratio"].median()) for k, v in fold_drop_values(frozen).items()}
    levels = {k: min(TV_LEVELS, key=lambda L: abs(fake[L] - real[k])) for k in real}
    res = {"fake_median_sd_ratio_by_level": fake, "train_median_sd_ratio_by_fold": real, "levels": levels}
    (ROOT / "B3_trialvar_fit.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


ONSET_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def calibrate_onset(n: int = 30) -> dict:
    """B5: simulator-only map from the onset dial to the measured onset (drop_measures, pre-cue
    baseline). Realism people 0..n-1 with their own dials but erd_onset set to each grid value;
    median measured onset per grid value, made monotone (running maximum)."""
    from scripts.sim_metrics import drop_measures
    frozen = load_frozen(CKPT, "cpu")
    pre = PreprocConfig(**frozen[0][3]["preproc"])
    long_pre = replace(pre, tmin=LONG.tmin, tmax=LONG.tmax)
    head = build_head_model()
    med, counts = [], []
    for g in ONSET_GRID:
        vals = []
        for i in range(n):
            rng = np.random.default_rng(i)
            dials = replace(sample_dials(rng), erd_onset=g)
            p = simulate_person(dials, head, n_trials=200, rest_seconds=0.0, seed=rng, cfg=long_pre)
            vals.append(drop_measures(p["X"], p["y"])["onset"])
        vals = np.array(vals)
        med.append(float(np.nanmedian(vals)))
        counts.append(int(np.isfinite(vals).sum()))
        print(f"dial {g:.2f}: measured median {med[-1]:.3f} s ({counts[-1]} of {n} measurable)", flush=True)
    mono = list(np.maximum.accumulate(med))
    res = {"dial_grid": ONSET_GRID, "measured_median": med, "measured_median_monotone": [float(x) for x in mono],
           "n_measurable": counts}
    (ROOT / "B5_onset_calibration.json").write_text(json.dumps(res, indent=2))
    return res


# Fake people under a variant

def fake_run(variant: str, name: str, n: int, extra: dict):
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    frozen = load_frozen(CKPT, device)
    pre = PreprocConfig(**frozen[0][3]["preproc"])
    long_pre = replace(pre, tmin=LONG.tmin, tmax=LONG.tmax)
    head = build_head_model()
    realism_for = variant_factory(variant, frozen, extra)
    sh = Shuffler(PROFILE_CONDS, 750, pre.sfreq, pre.tmin)
    rows, acc_rows, pa, pl, cm = [], [], [], [], []
    t0 = time.time()
    for i in range(n):
        groups: dict[str, tuple] = {}
        for net in frozen:
            key, real, *ov = realism_for(i, net[0])
            groups.setdefault(key, (real, ov[0] if ov else {}, []))[2].append(net)
        for key, (real, over, nets) in groups.items():
            rng = np.random.default_rng(i)
            dials = sample_dials(rng)
            if over:
                dials = replace(dials, **over)          # e.g. B5: erd_onset; rng stream unchanged
            p = simulate_person(dials, head, n_trials=200, rest_seconds=0.0, seed=rng, cfg=long_pre, realism=real)
            Xl, y = p["X"].astype(np.float64), p["y"]
            X = Xl[:, :, WIN]
            m, f, p_all, p_lap = person_metrics(X, y, Xl)
            rows.append({"person": i, "instance": key, "n_nets": len(nets), "erd_onset_dial": dials.erd_onset, **m})
            pa.append(p_all)
            pl.append(p_lap)
            fr, pm = signal.welch(X.mean(axis=1), 250.0, nperseg=750, axis=-1)
            cm.append(pm.mean(0))
            for (net, how), a in score_all(X, y, nets, device).items():
                acc_rows.append({"person": i, "instance": key, "network": net, "mode": how, "cond": "none", "acc": a})
            for cname, Zs in sh.versions(X, y, 100_000 + i):
                accs = [score_all(Z, y, nets, device) for Z in Zs]
                for kk in accs[0]:
                    acc_rows.append({"person": i, "instance": key, "network": kk[0], "mode": kk[1], "cond": cname,
                                     "acc": float(np.mean([a[kk] for a in accs]))})
        if i % 10 == 0:
            print(f"{name}: person {i} ({len(groups)} simulation(s)), {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_csv(out / "people.csv", index=False)
    pd.DataFrame(acc_rows).to_csv(out / "accuracy.csv", index=False)
    np.savez(out / "psd.npz", f=f, all=np.array(pa), lap=np.array(pl))
    np.savez(out / "fake_common_mean_psd.npz", f=fr, median=np.median(np.array(cm), axis=0))
    cfg = {"variant": variant, "n": n,
           "extra": {k: v for k, v in extra.items() if isinstance(v, (str, int, float, dict, list))}}
    (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str))


# Distances to real, bootstrap comparison

PROFILE_BANDS_BRAIN = ["1-4", "4-8", "8-13", "13-15", "15+"]    # < 1 Hz excluded while it is eye-like (A2)
COMMON = ["common_2-7", "common_8-13", "common_15-30"]
GUARDS = ["D_profile", "D_spec_plain", "D_spec_lap", "D_common", "D_amp", "D_curv", "D_ipsi", "D_sdratio", "D_curve"]


def load_fake(name: str, mode: str = "real"):
    d = ROOT / name
    people = pd.read_csv(d / "people.csv")
    acc = pd.read_csv(d / "accuracy.csv")
    acc = acc[acc["mode"] == mode].groupby(["person", "cond"])["acc"].mean().unstack("cond")
    per = people.drop(columns=["instance", "n_nets"]).groupby("person").mean(numeric_only=True)
    psd = np.load(d / "psd.npz")
    return per.join(acc), psd


def load_real():
    df = pd.read_csv(REAL / "people.csv").set_index("person")
    df = df.rename(columns={"acc_brain": "acc_brain", **{f"acc_{b}|across": f"{b}|across" for b in BANDS}})
    df["none"] = df["acc"]
    return df, np.load(REAL / "psd.npz")


def profile(t: pd.DataFrame, ref_col: str = "none") -> dict:
    m = t.mean()
    shares = {b: (m[ref_col] - m[f"{b}|across"]) for b in PROFILE_BANDS_BRAIN}
    tot = sum(shares.values())
    return {b: v / tot for b, v in shares.items()}


def distances(real: pd.DataFrame, rpsd, fake: pd.DataFrame, fpsd, ridx=None, fidx=None) -> dict:
    r = real if ridx is None else real.iloc[ridx]
    f = fake if fidx is None else fake.iloc[fidx]
    ra = rpsd["all"] if ridx is None else rpsd["all"][ridx]
    rl = rpsd["lap"] if ridx is None else rpsd["lap"][ridx]
    fa = fpsd["all_p"] if fidx is None else fpsd["all_p"][fidx]
    fl = fpsd["lap_p"] if fidx is None else fpsd["lap_p"][fidx]
    freqs = rpsd["f"]
    band = (freqs >= 1) & (freqs <= 45)
    spec = lambda a, b: float(np.mean(np.abs(np.log10(np.median(a, 0)[band]) - np.log10(np.median(b, 0)[band]))))
    pr, pf = profile(r), profile(f)
    k = np.polyfit(r["drop_lat_depth"], r["acc_brain"], 1)
    out = {
        "D_profile": float(sum(abs(pf[b] - pr[b]) for b in PROFILE_BANDS_BRAIN)),
        "D_spec_plain": spec(fa, ra), "D_spec_lap": spec(fl, rl),
        "D_common": float(np.mean([abs(f[c].median() - r[c].median()) for c in COMMON])),
        "D_amp": float(abs(np.log(f["amp_uv"].median() / r["amp_uv"].median()))),
        "D_curv": float(abs(f["curv_hi"].median() - r["curv_hi"].median())),
        "D_ipsi": float(abs(f["drop_ipsi"].median() - r["drop_ipsi"].median())),
        "D_sdratio": float(abs(f["drop_sd_ratio"].median() - r["drop_sd_ratio"].median())),
        "D_curve": float(abs(np.mean(f["none"] - np.polyval(k, f["drop_lat_depth"])))),
        "D_onset": float(abs(f["drop_onset"].median() - r["drop_onset"].median())),     # B5 target; reported only
        "W1_acc_brain": float(np.mean(np.abs(np.sort(np.quantile(f["none"], np.linspace(0, 1, 101)))
                                             - np.sort(np.quantile(r["acc_brain"], np.linspace(0, 1, 101)))))),
    }
    return out


def per_person_psd(name: str):
    """Average a fake person's PSDs over its simulation instances (one row per person)."""
    d = ROOT / name
    people = pd.read_csv(d / "people.csv")
    psd = np.load(d / "psd.npz")
    idx = people.groupby("person").indices
    order = sorted(idx)
    return {"f": psd["f"], "all_p": np.array([psd["all"][idx[p]].mean(0) for p in order]),
            "lap_p": np.array([psd["lap"][idx[p]].mean(0) for p in order])}


def summary_row(t: pd.DataFrame, real: bool = False) -> dict:
    m = t.median(numeric_only=True)
    out = {"acc_mean": float(t["none"].mean()), "amp_uv": float(m["amp_uv"]), "curv_hi": float(m["curv_hi"]),
           **{c: float(m[c]) for c in COMMON},
           **{k: float(m[f"drop_{k}"]) for k in ("contra", "ipsi", "sd_ratio", "onset", "lat_depth")}}
    if real:
        out["acc_brain_mean"] = float(t["acc_brain"].mean())
    out["profile"] = profile(t)
    return out


def compare(base: str, var: str, target: str, n_boot: int = 1000, mode: str = "real"):
    real, rpsd = load_real()
    fb, fv = load_fake(base, mode)[0], load_fake(var, mode)[0]
    pb, pv = per_person_psd(base), per_person_psd(var)
    d0, d1 = distances(real, rpsd, fb, pb), distances(real, rpsd, fv, pv)
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(n_boot):
        ri = rng.choice(len(real), len(real))
        fi = rng.choice(len(fb), len(fb))                      # same fake people for both (paired)
        a, b = distances(real, rpsd, fb, pb, ri, fi), distances(real, rpsd, fv, pv, ri, fi)
        diffs.append({k: b[k] - a[k] for k in a})
    diffs = pd.DataFrame(diffs)
    ci = {k: [float(diffs[k].quantile(0.025)), float(diffs[k].quantile(0.975))] for k in diffs}
    improved = d1[target] <= 0.75 * d0[target] and ci[target][1] < 0
    worse = [g for g in GUARDS if g != target and d1[g] - d0[g] > 0.10 * d0[g] and ci[g][0] > 0]
    verdict = "PASS" if improved and not worse else "FAIL"
    res = {"base": base, "variant": var, "target": target, "mode": mode, "distances_base": d0, "distances_variant": d1,
           "diff_ci": ci, "target_improved": bool(improved), "guards_worse": worse, "verdict": verdict,
           "summary": {"real": summary_row(real, True), "base": summary_row(fb), "variant": summary_row(fv)},
           "self_mode_acc": {"base": float(load_fake(base, "self")[0]["none"].mean()),
                             "variant": float(load_fake(var, "self")[0]["none"].mean())}}
    out = ROOT / var
    (out / f"compare_vs_{base}.json").write_text(json.dumps(res, indent=2))
    lines = [f"## {var} vs {base} (target {target}): **{verdict}**", "",
             "| distance to real | base | variant | change [95% CI] |", "|---|---|---|---|"]
    for k in d0:
        lines.append(f"| {k}{' (target)' if k == target else ''} | {d0[k]:.4f} | {d1[k]:.4f} | "
                     f"{d1[k] - d0[k]:+.4f} [{ci[k][0]:+.4f}, {ci[k][1]:+.4f}] |")
    lines += ["", f"Target improved ≥ 25% with CI below 0: {improved}. Guards worse: {worse or 'none'}.", "",
              "| measure (median; accuracy mean) | real | base | variant |", "|---|---|---|---|"]
    s = res["summary"]
    for k in ("acc_mean", "amp_uv", "curv_hi", *COMMON, "contra", "ipsi", "sd_ratio", "onset", "lat_depth"):
        lines.append(f"| {k} | {s['real'][k]:.3f} | {s['base'][k]:.3f} | {s['variant'][k]:.3f} |")
    lines.append(f"| acc_brain_mean (real, < 1 Hz shuffled) | {s['real']['acc_brain_mean']:.3f} | | |")
    lines.append(f"| acc_mean, 'self' normalisation | | {res['self_mode_acc']['base']:.3f} | {res['self_mode_acc']['variant']:.3f} |")
    for b in PROFILE_BANDS_BRAIN:
        lines.append(f"| profile {b} | {s['real']['profile'][b]:.3f} | {s['base']['profile'][b]:.3f} | {s['variant']['profile'][b]:.3f} |")
    (out / f"compare_vs_{base}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/eegnet_dev", help="baseline run with the frozen networks")
    ap.add_argument("--root", default="results/overnight", help="output folder (and its A1_real_bands)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("real")
    f = sub.add_parser("fake")
    f.add_argument("variant")
    f.add_argument("--name", required=True)
    f.add_argument("--n", type=int, default=100)
    f.add_argument("--base", default="B0_baseline", help="baseline run (for the common-signal fit)")
    f.add_argument("--levels", help="trialvar_fold: json {fold: level}")
    sub.add_parser("fitlevels")
    sub.add_parser("calibrate_onset")
    c = sub.add_parser("compare")
    c.add_argument("base")
    c.add_argument("variant")
    c.add_argument("--target", required=True)
    c.add_argument("--mode", default="real")
    args = ap.parse_args()
    if (args.ckpt, args.root) != ("results/eegnet_dev", "results/overnight"):
        configure(args.ckpt, args.root)
    if args.cmd == "real":
        real_reference()
    elif args.cmd == "fake":
        extra = {"base": args.base}
        if args.levels:
            extra["levels"] = json.loads(args.levels)
        fake_run(args.variant, args.name, args.n, extra)
    elif args.cmd == "fitlevels":
        fit_trialvar_levels()
    elif args.cmd == "calibrate_onset":
        calibrate_onset()
    else:
        compare(args.base, args.variant, args.target, mode=args.mode)


if __name__ == "__main__":
    main()
