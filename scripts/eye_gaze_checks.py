"""Stage 1 at 5 Hz: is the eye-movement shortcut gone? (pre-registered)

Real people only (session 2); each dev-fold network scores its own 9 test people with its training
scaler, as in Stage 1. Nothing is trained or tuned; the HEOG regression coefficients are fitted per
person without labels and used only here.

    python -m scripts.eye_gaze_checks stage1                 # old vs new accuracy (mean, median, folds, people)
    python -m scripts.eye_gaze_checks bands --run 4a_real_bands      # 4a verdict (band_profile --preset hp5 output)
    python -m scripts.eye_gaze_checks eog --which old        # 4b, old networks + 0.5-45 Hz HEOG (sensitivity)
    python -m scripts.eye_gaze_checks eog --which new        # 4b, new networks + 5-45 Hz HEOG
    python -m scripts.eye_gaze_checks eog-judge              # 4b verdict
    python -m scripts.eye_gaze_checks eyesize                # 4c verdict

Outputs: results/hp5/<check>/ (json + md, per-person csv).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from eegproj.channels import CHANNELS
from eegproj.data import PreprocConfig, load_subjects
from eegproj.folds import ALL_SUBJECTS

OLD, NEW = Path("results/eegnet_dev"), Path("results/eegnet_dev_hp5")
ROOT = Path("results/hp5")
CHANCE = 0.5 + 1.645 * 0.5 / np.sqrt(200)        # one-sided 5% at 200 trials, as in the realism check
N_BOOT = 2000
ALPHA = 0.05
EYE_FILES = {"old": "cache/eyechan_s{:02d}.npz", "new": "cache/eyechan_lfreq5p0_s{:02d}.npz"}
CKPT = {"old": OLD, "new": NEW}
WIN = slice(500, 1250)                          # 0.5-3.5 s inside the -1.5 to 3.5 s eye-channel trials


def _wilcoxon(a, b, **kw) -> float:
    try:
        return float(stats.wilcoxon(a, b, **kw).pvalue)
    except ValueError:
        return float("nan")


def _boot_upper(x: np.ndarray, rng, q: float = 97.5) -> float:
    idx = rng.integers(0, len(x), (N_BOOT, len(x)))
    return float(np.percentile(x[idx].mean(1), q))


def _write(out: Path, name: str, res: dict, md: list[str]):
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res, indent=2, default=float))
    (out / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# Old vs new Stage 1

def _acc(run: Path) -> pd.DataFrame:
    return pd.read_csv(run / "per_subject.csv").set_index("subject").sort_index()


def stage1():
    o, n = _acc(OLD), _acc(NEW)
    assert list(o.index) == list(n.index) == ALL_SUBJECTS and (o.fold == n.fold).all()
    desc = lambda a: {"mean": a.mean(), "sd": a.std(), "median": a.median(), "min": a.min(), "max": a.max(),
                      "above_chance": int((a > CHANCE).sum()), "below_70": int((a < 0.70).sum())}
    res = {"chance_threshold": CHANCE, "old": desc(o.acc), "new": desc(n.acc),
           "diff_mean": float((n.acc - o.acc).mean()), "wilcoxon_p": _wilcoxon(o.acc, n.acc),
           "people_lower": int((n.acc < o.acc).sum()), "people_higher": int((n.acc > o.acc).sum()),
           "spearman_old_new": float(stats.spearmanr(o.acc, n.acc)[0]), "folds": {}}
    for f in sorted(o.fold.unique()):
        res["folds"][f] = {"old": float(o.acc[o.fold == f].mean()), "new": float(n.acc[n.fold == f].mean()),
                           "best_epoch_old": int(o.best_epoch[o.fold == f].iloc[0]),
                           "best_epoch_new": int(n.best_epoch[n.fold == f].iloc[0]),
                           "val_acc_old": float(o.val_acc[o.fold == f].iloc[0]),
                           "val_acc_new": float(n.val_acc[n.fold == f].iloc[0])}
    per = pd.DataFrame({"fold": o.fold, "old": o.acc, "new": n.acc, "diff": n.acc - o.acc})
    out = ROOT / "stage1_compare"
    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / "per_person.csv")
    md = ["## Stage 1, old (0.5 Hz) vs new (5 Hz) high-pass, EEGNet, 6 dev folds, 54 people", "",
          "| | old | new |", "|---|---|---|"]
    for k, lab in (("mean", "mean %"), ("sd", "SD"), ("median", "median %"), ("min", "min %"), ("max", "max %")):
        md.append(f"| {lab} | {100 * res['old'][k]:.1f} | {100 * res['new'][k]:.1f} |")
    md += [f"| above chance (> {100 * CHANCE:.1f}%) | {res['old']['above_chance']} | {res['new']['above_chance']} |",
           f"| below 70% | {res['old']['below_70']} | {res['new']['below_70']} |", "",
           f"New − old: {100 * res['diff_mean']:+.1f} points (paired Wilcoxon p {res['wilcoxon_p']:.2g}; "
           f"{res['people_lower']} lower, {res['people_higher']} higher); Spearman old vs new {res['spearman_old_new']:.2f}.", "",
           "| fold | old % | new % | best epoch old / new | val acc old / new |", "|---|---|---|---|---|"]
    for f, v in res["folds"].items():
        md.append(f"| {f} | {100 * v['old']:.1f} | {100 * v['new']:.1f} | {v['best_epoch_old']} / {v['best_epoch_new']} | "
                  f"{v['val_acc_old']:.3f} / {v['val_acc_new']:.3f} |")
    md += ["", "| person | fold | old % | new % | new − old |", "|---|---|---|---|---|"]
    for s, r in per.iterrows():
        md.append(f"| {s} | {r.fold} | {100 * r.old:.1f} | {100 * r.new:.1f} | {100 * r['diff']:+.1f} |")
    _write(out, "stage1_compare", res, md)


# Eye-movement size (4c's measure; also used in 4a's report)

def eye_size() -> pd.Series:
    """h = |(d_F9 - d_F10) / 2|, d = left - right difference of the 0.5-3.5 s trial mean (0.5-45 Hz eye
    channels, session 2), as in sim_compare_timing's low-eye third. Cached in results/hp5/eye_size.csv."""
    path = ROOT / "eye_size.csv"
    if path.exists():
        return pd.read_csv(path).set_index("person")["h"]
    from scripts.eye_slow_difference import person
    rows = []
    for s in ALL_SUBJECTS:
        d = person(s)[0]
        rows.append({"person": s, "h": abs((d["F9"] - d["F10"]) / 2), "d_F9": d["F9"], "d_F10": d["F10"]})
    ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return pd.DataFrame(rows).set_index("person")["h"]


# 4a: band shuffles

def bands(run: str):
    df = pd.read_csv(ROOT / run / "per_condition.csv")
    w = df[df["mode"] == "real"].groupby(["person", "cond"])["acc"].mean().unstack("cond")
    rng = np.random.default_rng(0)
    rows, res = [], {"run": run, "n_people": len(w), "none_mean": float(w["none"].mean()), "bands": {}}
    for b in ("lt5", "5-8", "8-13", "13-15"):
        rb = {}
        for seg in ("full", "early", "late"):
            sfx = "" if seg == "full" else f"|{seg}"
            ac, wi = w[f"{b}|across{sfx}"], w[f"{b}|within{sfx}"]
            info = wi - ac
            rb[seg] = {"across": float(ac.mean()), "within": float(wi.mean()),
                       "across_drop": float((w["none"] - ac).mean()), "across_p": _wilcoxon(w["none"], ac),
                       "info": float(info.mean()), "info_p": _wilcoxon(wi, ac),
                       "info_upper95": _boot_upper(info.values, rng)}
            rows.append(f"| {b} | {seg} | {100 * rb[seg]['across_drop']:+.1f} (p {rb[seg]['across_p']:.2g}) | "
                        f"{100 * rb[seg]['info']:+.1f} (p {rb[seg]['info_p']:.2g}; upper {100 * rb[seg]['info_upper95']:.1f}) |")
        e = w[f"{b}|within|early"] - w[f"{b}|across|early"]
        l = w[f"{b}|within|late"] - w[f"{b}|across|late"]
        rb["early_minus_late"] = float((e - l).mean())
        rb["early_vs_late_p"] = _wilcoxon(e, l)
        rb["early_dominant"] = bool(e.mean() > l.mean() and rb["early_vs_late_p"] < ALPHA)
        share = lambda ee, ll: ee.mean() / (ee.mean() + ll.mean()) if (ee.mean() + ll.mean()) > 0 else np.nan
        bs = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(w), len(w))
            bs.append(share(e.iloc[i], l.iloc[i]))
        rb["early_share"] = float(share(e, l))
        rb["early_share_ci"] = [float(x) for x in np.nanpercentile(bs, [2.5, 97.5])]
        res["bands"][b] = rb
    ctrl = res["bands"]["8-13"]["full"]
    sensitive = ctrl["across_drop"] >= 0.05 and ctrl["across_p"] < ALPHA
    gaze = {b: bool(res["bands"][b]["early"]["info"] >= 0.02 and res["bands"][b]["early"]["info_p"] < ALPHA
                    and res["bands"][b]["early_dominant"]) for b in ("5-8", "lt5")}
    none = sensitive and all(res["bands"][b]["early"]["info_upper95"] < 0.02 for b in ("5-8", "lt5"))
    verdict = "GAZE-LIKE INFORMATION REMAINS" if any(gaze.values()) else "NONE" if none else "INCONCLUSIVE"
    flag_58 = (res["bands"]["5-8"]["full"]["info"] >= 0.02 and not res["bands"]["5-8"]["early_dominant"])
    h = eye_size().reindex(w.index)
    e813 = w["8-13|within|early"] - w["8-13|across|early"]
    rho = stats.spearmanr(e813, h)
    res.update({"sensitive": bool(sensitive), "gaze_by_band": gaze, "verdict": verdict,
                "flag_5_8_not_early": bool(flag_58),
                "rho_813_early_info_vs_eye_size": [float(rho[0]), float(rho[1])]})
    md = [f"## 4a band shuffles, new networks ({res['n_people']} people, unshuffled {100 * res['none_mean']:.1f}%): **{verdict}**", "",
          "| band | part | across drop, pts | info (within − across), pts (upper 95%) |", "|---|---|---|---|", *rows, "",
          "| band | early − late info (pts) | p | early-dominant | early share [95%] |", "|---|---|---|---|---|"]
    for b, rb in res["bands"].items():
        md.append(f"| {b} | {100 * rb['early_minus_late']:+.1f} | {rb['early_vs_late_p']:.2g} | {rb['early_dominant']} | "
                  f"{rb['early_share']:.2f} [{rb['early_share_ci'][0]:.2f}, {rb['early_share_ci'][1]:.2f}] |")
    md += ["", f"Positive control (8-13 Hz full-window across drop ≥ 5 pts, p < 0.05): sensitive = {sensitive}.",
           f"Gaze-like by band (early info ≥ 2 pts, p < 0.05, early-dominant): {gaze}.",
           f"5-8 Hz information ≥ 2 pts that is not early-dominated (flag): {flag_58}.",
           f"Spearman ρ, per-person 8-13 Hz early info vs eye-movement size: {rho[0]:+.2f} (p {rho[1]:.2g})."]
    _write(ROOT / run, "verdict_4a", res, md)


# 4b: HEOG regression

def heog_versions(X: np.ndarray, H: np.ndarray, y: np.ndarray) -> tuple[dict, np.ndarray]:
    """X (trials, chans, times), H (trials, times) = F9 - F10 in the same pipeline, y labels.
    Returns {"own", "control", "control2"} and the per-channel coefficients b.

    own       X_c - b_c (H - mean(H)), b_c least squares over all trials and samples (no labels)
    control   X_c - b_c (H - class mean of H, leave-one-out): the same trial-to-trial HEOG removed, the
              class-locked mean eye waveform kept (pre-registered)
    control2  own + b_c (class mean - overall mean, both leave-one-out): adds back only the class-specific
              part of the mean eye waveform (reported only)"""
    X, H = X.astype(np.float64), H.astype(np.float64)
    Hc = H - H.mean()
    Xc = X - X.mean(axis=(0, 2), keepdims=True)
    b = np.einsum("ict,it->c", Xc, Hc) / np.sum(Hc ** 2)
    own = X - b[None, :, None] * Hc[:, None, :]
    loo_class = np.empty_like(H)
    for k in np.unique(y):
        m = y == k
        loo_class[m] = (H[m].sum(0, keepdims=True) - H[m]) / (m.sum() - 1)
    loo_all = (H.sum(0, keepdims=True) - H) / (len(H) - 1)
    control = X - b[None, :, None] * (H - loo_class)[:, None, :]
    control2 = own + b[None, :, None] * (loo_class - loo_all)[:, None, :]
    return {"own": own, "control": control, "control2": control2}, b


def _slow_asym(X: np.ndarray, y: np.ndarray, a: str, c: str) -> float:
    """Antisymmetric left - right class difference of the window mean at a mirror pair (µV)."""
    i, j = CHANNELS.index(a), CHANNELS.index(c)
    d = X[y == 0].mean(axis=(0, 2)) - X[y == 1].mean(axis=(0, 2))
    return float((d[i] - d[j]) / 2)


def eog(which: str):
    from eegproj.fake_eval import load_frozen, predict_array
    from eegproj.train import get_device
    device = get_device()
    frozen = load_frozen(CKPT[which], device)
    pre = PreprocConfig(**frozen[0][3]["preproc"])
    rows = []
    for name, model, scaler, meta in frozen:
        data = load_subjects(meta["test"], pre)
        for s in meta["test"]:
            X, y = data[s]["2"]["X"], data[s]["2"]["y"]
            z = np.load(EYE_FILES[which].format(s))
            names = list(z["channels"])
            E, ye = z["2/X"][:, :, WIN].astype(np.float64), z["2/y"]
            assert len(ye) == len(y) and (ye == y).all(), f"s{s}: eye-channel trials differ"
            check = float(np.abs(E[:, names.index("C3")] - X[:, CHANNELS.index("C3")]).max())
            if check >= 0.01:
                raise SystemExit(f"s{s}: same-pipeline check failed (C3 differs by {check:.4f} µV)")
            H = E[:, names.index("F9")] - E[:, names.index("F10")]
            vers, b = heog_versions(X, H, y)
            acc = lambda Z: float((predict_array(model, scaler.transform(Z.astype(np.float32)), device) == y).mean())
            var_removed = 1 - vers["own"].var(axis=(0, 2)) / X.astype(np.float64).var(axis=(0, 2))
            row = {"person": s, "network": name, "which": which, "check_C3_uV": check,
                   "acc_none": acc(X), **{f"acc_{k}": acc(v) for k, v in vers.items()},
                   "heog_rms_uV": float(H.std()), "heog_class_diff_rms_uV": float((H[y == 0].mean(0) - H[y == 1].mean(0)).std()),
                   "var_removed_mean": float(var_removed.mean()), "var_removed_max": float(var_removed.max()),
                   **{f"b_{c}": float(b[CHANNELS.index(c)]) for c in ("Fz", "FC5", "FC6", "C3", "C4", "P3", "P4")},
                   "slow_asym_FC5_FC6_before": _slow_asym(X, y, "FC5", "FC6"),
                   "slow_asym_FC5_FC6_after": _slow_asym(vers["own"], y, "FC5", "FC6"),
                   "slow_asym_C3_C4_before": _slow_asym(X, y, "C3", "C4"),
                   "slow_asym_C3_C4_after": _slow_asym(vers["own"], y, "C3", "C4")}
            rows.append(row)
            print(f"{which} {name} s{s:02d} none {row['acc_none']:.3f} own {row['acc_own']:.3f} "
                  f"control {row['acc_control']:.3f} control2 {row['acc_control2']:.3f} (C3 check {check:.2e})", flush=True)
    out = ROOT / "4b_heog"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).sort_values("person")
    df.to_csv(out / f"per_person_{which}.csv", index=False)
    if which == "old":       # must reproduce Stage 1 person by person
        ok = np.allclose(df.set_index("person")["acc_none"], _acc(OLD).acc.loc[df.person].values)
    else:
        ok = np.allclose(df.set_index("person")["acc_none"], _acc(NEW).acc.loc[df.person].values)
    print(f"unregressed accuracy reproduces {CKPT[which]}/per_subject.csv: {ok}")


def _eog_stats(df: pd.DataFrame, rng) -> dict:
    drop = df.acc_none - df.acc_own
    info = df.acc_control - df.acc_own
    info2 = df.acc_control2 - df.acc_own
    return {"none": float(df.acc_none.mean()), "own": float(df.acc_own.mean()), "control": float(df.acc_control.mean()),
            "control2": float(df.acc_control2.mean()),
            "drop": float(drop.mean()), "drop_p": _wilcoxon(df.acc_none, df.acc_own),
            "drop_upper95": _boot_upper(drop.values, rng), "drop_worse_better": [int((drop > 0).sum()), int((drop < 0).sum())],
            "info": float(info.mean()), "info_p": _wilcoxon(df.acc_control, df.acc_own),
            "info2": float(info2.mean()), "info2_p": _wilcoxon(df.acc_control2, df.acc_own),
            "var_removed_mean": float(df.var_removed_mean.mean()),
            "slow_asym_FC5_FC6": [float(df.slow_asym_FC5_FC6_before.mean()), float(df.slow_asym_FC5_FC6_after.mean())],
            "slow_asym_C3_C4": [float(df.slow_asym_C3_C4_before.mean()), float(df.slow_asym_C3_C4_after.mean())],
            "max_check_C3_uV": float(df.check_C3_uV.max())}


def eog_judge():
    out = ROOT / "4b_heog"
    rng = np.random.default_rng(0)
    old = pd.read_csv(out / "per_person_old.csv")
    new = pd.read_csv(out / "per_person_new.csv")
    so, sn = _eog_stats(old, rng), _eog_stats(new, rng)
    sensitive = so["drop"] >= 0.05 and so["drop_p"] < ALPHA
    used = sn["drop"] >= 0.02 and sn["drop_p"] < ALPHA
    gone = sensitive and sn["drop_upper95"] < 0.02
    verdict = "GAZE STILL USED" if used else "GONE" if gone else "INCONCLUSIVE"
    note = ""
    if used and not (sn["info"] >= 0.02 and sn["info_p"] < ALPHA):
        note = "drop present, control points to disruption"
    h = eye_size()
    for d, s in ((old, so), (new, sn)):
        r = stats.spearmanr((d.acc_none - d.acc_own).values, h.loc[d.person].values)
        s["rho_drop_vs_eye_size"] = [float(r[0]), float(r[1])]
    res = {"old": so, "new": sn, "sensitive": bool(sensitive), "verdict": verdict, "note": note}
    md = [f"## 4b HEOG (F9 − F10) regressed out of the 26 channels: **{verdict}**{' (' + note + ')' if note else ''}", "",
          "| | old networks, 0.5 Hz HEOG | new networks, 5 Hz HEOG |", "|---|---|---|"]
    for k, lab in (("none", "accuracy, unregressed %"), ("own", "accuracy, HEOG regressed out %"),
                   ("control", "accuracy, control (class-mean eye waveform kept) %"),
                   ("control2", "accuracy, control2 (class-specific part only; reported) %")):
        md.append(f"| {lab} | {100 * so[k]:.1f} | {100 * sn[k]:.1f} |")
    for s_ in (so, sn):
        s_["_drop"] = f"{100 * s_['drop']:+.1f} (p {s_['drop_p']:.2g}; upper 95% {100 * s_['drop_upper95']:.1f}; " \
                      f"{s_['drop_worse_better'][0]} worse / {s_['drop_worse_better'][1]} better)"
        s_["_info"] = f"{100 * s_['info']:+.1f} (p {s_['info_p']:.2g}); control2 {100 * s_['info2']:+.1f} (p {s_['info2_p']:.2g})"
    md += [f"| drop = none − regressed, pts | {so.pop('_drop')} | {sn.pop('_drop')} |",
           f"| info = control − regressed, pts | {so.pop('_info')} | {sn.pop('_info')} |",
           f"| mean share of channel variance removed | {so['var_removed_mean']:.3f} | {sn['var_removed_mean']:.3f} |",
           f"| slow L−R asymmetry FC5/FC6 before → after, µV | {so['slow_asym_FC5_FC6'][0]:+.2f} → {so['slow_asym_FC5_FC6'][1]:+.2f} | "
           f"{sn['slow_asym_FC5_FC6'][0]:+.2f} → {sn['slow_asym_FC5_FC6'][1]:+.2f} |",
           f"| Spearman ρ(drop, eye-movement size) | {so['rho_drop_vs_eye_size'][0]:+.2f} (p {so['rho_drop_vs_eye_size'][1]:.2g}) | "
           f"{sn['rho_drop_vs_eye_size'][0]:+.2f} (p {sn['rho_drop_vs_eye_size'][1]:.2g}) |", "",
           f"Sensitive (old networks drop ≥ 5 pts, p < 0.05): {sensitive}. Same-pipeline C3 check, max |Δ|: "
           f"old {so['max_check_C3_uV']:.2e} µV, new {sn['max_check_C3_uV']:.2e} µV."]
    _write(out, "verdict_4b", res, md)


# 4c: accuracy vs eye-movement size

def _partial_spearman(a, b, c) -> float:
    ra, rb, rc = (stats.rankdata(v) for v in (a, b, c))
    res = lambda v: v - np.polyval(np.polyfit(rc, v, 1), rc)
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def eyesize():
    h = eye_size()
    o, n = _acc(OLD).acc, _acc(NEW).acc
    lat = pd.read_csv("results/overnight/scorecard_real/people.csv").set_index("person")["drop_lat_depth"]
    people = ALL_SUBJECTS
    h, o, n, lat = h.loc[people].values, o.loc[people].values, n.loc[people].values, lat.loc[people].values
    r_new = stats.spearmanr(n, h, alternative="greater")
    r_old = stats.spearmanr(o, h, alternative="greater")
    rng = np.random.default_rng(0)
    d = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(h), len(h))
        d.append(stats.spearmanr(o[i], h[i])[0] - stats.spearmanr(n[i], h[i])[0])
    ci = [float(x) for x in np.percentile(d, [2.5, 97.5])]
    still = r_new[0] > 0 and r_new[1] < ALPHA
    no_longer = (not still) and (r_old[0] - r_new[0]) > 0 and ci[0] > 0
    verdict = "STILL TRACKS" if still else "NO LONGER TRACKS" if no_longer else "INCONCLUSIVE"
    thirds = pd.qcut(h, 3, labels=["low", "mid", "high"])
    by = pd.DataFrame({"third": thirds, "old": o, "new": n, "h": h}).groupby("third", observed=True).mean()
    r_diff = stats.spearmanr(o - n, h)
    res = {"rho_new": float(r_new[0]), "p_new_one_sided": float(r_new[1]),
           "rho_old": float(r_old[0]), "p_old_one_sided": float(r_old[1]),
           "rho_old_minus_new": float(r_old[0] - r_new[0]), "rho_old_minus_new_ci": ci,
           "partial_rho_new_given_lat": _partial_spearman(n, h, lat),
           "partial_rho_old_given_lat": _partial_spearman(o, h, lat),
           "rho_old_minus_new_acc_vs_h": [float(r_diff[0]), float(r_diff[1])],
           "thirds": by.to_dict(orient="index"), "verdict": verdict}
    md = [f"## 4c accuracy vs eye-movement size (54 people): **{verdict}**", "",
          "| | old networks | new networks |", "|---|---|---|",
          f"| Spearman ρ(accuracy, h), one-sided p | {res['rho_old']:+.2f} ({res['p_old_one_sided']:.2g}) | "
          f"{res['rho_new']:+.2f} ({res['p_new_one_sided']:.2g}) |",
          f"| partial ρ given lateralised mu drop | {res['partial_rho_old_given_lat']:+.2f} | {res['partial_rho_new_given_lat']:+.2f} |"]
    for t, v in by.iterrows():
        md.append(f"| mean accuracy, {t} third of h (h ≈ {v.h:.2f} µV) | {100 * v.old:.1f} | {100 * v.new:.1f} |")
    md += ["", f"ρ_old − ρ_new = {res['rho_old_minus_new']:+.2f}, 95% paired bootstrap [{ci[0]:+.2f}, {ci[1]:+.2f}].",
           f"Spearman ρ(old − new accuracy, h) = {r_diff[0]:+.2f} (p {r_diff[1]:.2g})."]
    _write(ROOT / "4c_eyesize", "verdict_4c", res, md)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stage1")
    b = sub.add_parser("bands")
    b.add_argument("--run", default="4a_real_bands")
    e = sub.add_parser("eog")
    e.add_argument("--which", choices=["old", "new"], required=True)
    sub.add_parser("eog-judge")
    sub.add_parser("eyesize")
    args = ap.parse_args()
    if args.cmd == "stage1":
        stage1()
    elif args.cmd == "bands":
        bands(args.run)
    elif args.cmd == "eog":
        eog(args.which)
    elif args.cmd == "eog-judge":
        eog_judge()
    else:
        eyesize()


if __name__ == "__main__":
    main()
