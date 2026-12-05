"""Stage 3 rerun with the 5 Hz networks and the frozen simulator (pre-registered).

Frozen simulator: sim.py with `combo:common_fold_unitgain+filter_mne` (B2u + B1), everything else off. B2u is
fitted per fold on that fold's training people (session 1), so fold k's network scores fold k's version of every
fake person. The dial sweep, the measurements and the summary are the original Stage 3 code (eegproj/dialtest.py,
eegproj/measure.py); only the simulator flags and the per-fold scoring are new. Nothing is overwritten.

    python -m scripts.sim_dial_test sweep --dial erd_depth --l-freq 5.0     # one process per dial
    python -m scripts.sim_dial_test fake --l-freq 5.0                       # measure_fake, 60 people
    python -m scripts.sim_dial_test real --l-freq 5.0                       # measure_real, session 1
    python -m scripts.sim_dial_test report                                  # tables, figures, report.json
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

CKPT = Path("results/eegnet_dev_hp5")
SCORE_ROOT = "results/hp5"                     # where the 5 Hz B0 fake spectrum for B2u lives
VARIANT = "combo:common_fold_unitgain+filter_mne"
EXTRA = {"base": "B0_baseline"}
DIAL_OUT = Path("results/dialtest_eegnet_hp5_frozen")
REAL_OUT = Path("results/reality_eegnet_hp5_frozen")
OLD_DIAL, OLD_REAL = Path("results/dialtest_eegnet"), Path("results/reality_eegnet")
SESSION = "1"
REPEATS, TRIALS, SEED = 10, 200, 0
N_FAKE, FAKE_SEED = 60, 10_000
N_BOOT = 2000


def _fresh(path: Path):
    if path.exists():
        raise SystemExit(f"{path} exists; this script never overwrites")
    path.parent.mkdir(parents=True, exist_ok=True)


def setup(l_freq: float, device):
    import scripts.sim_scorecard as rs
    from eegproj.data import PreprocConfig
    from eegproj.fake_eval import load_frozen
    from eegproj.sim import build_head_model
    rs.configure(str(CKPT), SCORE_ROOT)
    frozen = load_frozen(CKPT, device)
    pre = PreprocConfig(**frozen[0][3]["preproc"])
    if pre.l_freq != l_freq or l_freq != 5.0:
        raise SystemExit(f"--l-freq {l_freq} but the frozen networks use {pre.l_freq}; this rerun is 5.0 only")
    realism_for = rs.variant_factory(VARIANT, frozen, EXTRA)
    return frozen, pre, build_head_model(), realism_for


def frozen_record(frozen) -> dict:
    import hashlib
    return {"sim_py_md5": hashlib.md5(Path("eegproj/sim.py").read_bytes()).hexdigest(), "variant": VARIANT,
            "b2u_base": f"{SCORE_ROOT}/{EXTRA['base']}/fake_common_mean_psd.npz", "networks": str(CKPT),
            "folds": [n for n, *_ in frozen], "preproc": frozen[0][3]["preproc"]}


def run_sweep(dial: str, l_freq: float):
    from eegproj.dialtest import SWEEP
    from eegproj.fake_eval import score_person
    from eegproj.sim import Dials, simulate_person
    from eegproj.train import get_device
    out = DIAL_OUT / "parts" / f"{dial}.csv"
    _fresh(out)
    device = get_device()
    frozen, pre, head, realism_for = setup(l_freq, device)
    rows, t0 = [], time.time()
    for value in SWEEP[dial]:
        for r in range(REPEATS):
            row = {"dial": dial, "value": value, "repeat": r}
            for net in frozen:
                key, real, *ov = realism_for(r, net[0])
                assert not (ov and ov[0]), "the frozen simulator overrides no dial"
                person = simulate_person(replace(Dials(), **{dial: value}), head, n_trials=TRIALS, rest_seconds=0.0,
                                         seed=SEED + r, cfg=pre, realism=real)
                row[f"acc_{net[0]}"] = score_person(person, [net], device, "real")[net[0]]
                row[f"instance_{net[0]}"] = key
            row["acc"] = float(np.mean([row[f"acc_{n}"] for n, *_ in frozen]))
            rows.append(row)
        print(f"{dial} = {value:<5g} accuracy {np.mean([x['acc'] for x in rows[-REPEATS:]]):.3f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    rec = DIAL_OUT / "frozen_simulator.json"
    if not rec.exists():
        rec.write_text(json.dumps(frozen_record(frozen), indent=2))


def run_fake(l_freq: float):
    from eegproj.measure import MEASURED, measure_person
    from eegproj.sim import sample_dials, simulate_person
    out = REAL_OUT / "measure_check.csv"
    _fresh(out)
    frozen, pre, head, realism_for = setup(l_freq, "cpu")
    rows = []
    for i in range(N_FAKE):
        fold = f"dev{i % 6}_rep0"
        key, real, *ov = realism_for(FAKE_SEED + i, fold)
        rng = np.random.default_rng(FAKE_SEED + i)
        dials = sample_dials(rng)
        person = simulate_person(dials, head, seed=rng, cfg=pre, realism=real)      # 200 trials + 60 s rest
        m = measure_person(person, pre.sfreq, pre.tmin)
        rows.append({"person": i, "fold": fold, "instance": key, **{f"true_{k}": getattr(dials, k) for k in MEASURED},
                     **{f"meas_{k}": m[k] for k in MEASURED}})
    pd.DataFrame(rows).to_csv(out, index=False)
    (REAL_OUT / "frozen_simulator.json").write_text(json.dumps(frozen_record(frozen), indent=2))
    print(f"-> {out}")


def run_real(l_freq: float):
    from eegproj.data import PreprocConfig, load_subjects
    from eegproj.dialtest import measure_real
    from eegproj.folds import ALL_SUBJECTS
    out = REAL_OUT / "reality.csv"
    _fresh(out)
    pre = PreprocConfig(l_freq=l_freq)
    acc = pd.read_csv(CKPT / "per_subject.csv").groupby("subject")["acc"].mean().rename("acc")
    real = measure_real(load_subjects(ALL_SUBJECTS, pre), SESSION, pre.sfreq, pre.tmin).merge(acc, on="subject")
    real.to_csv(out, index=False)
    print(f"-> {out} ({len(real)} people, session {SESSION}, {pre})")


# Report

def curve_at(curve: pd.Series, x: float) -> float:
    """Mean accuracy curve (index = swept values) read at x, clipped to the swept range, linear in between."""
    xs = curve.index.values.astype(float)
    return float(np.interp(np.clip(x, xs.min(), xs.max()), xs, curve.values))


def boot_falls(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Resample the 10 fake people (same draw at every value of a dial, all dials): falls per draw."""
    piv = {d: g.pivot(index="repeat", columns="value", values="acc") for d, g in df.groupby("dial")}
    reps = next(iter(piv.values())).index.values
    out = []
    for _ in range(N_BOOT):
        pick = rng.choice(reps, len(reps))
        out.append({d: float(p.loc[pick].mean().max() - p.loc[pick].mean().min()) for d, p in piv.items()})
    return pd.DataFrame(out)


def report():
    from scipy.stats import spearmanr
    from eegproj.dialtest import LABELS, summarise
    from eegproj.measure import MEASURED
    from eegproj.plots import plot_dial_curves, plot_measure_check, plot_reality
    from eegproj.sim import MAIN_DIALS

    parts = [pd.read_csv(DIAL_OUT / "parts" / f"{d}.csv") for d in MAIN_DIALS]
    df = pd.concat(parts, ignore_index=True)
    for p in (DIAL_OUT / "dialtest.csv", DIAL_OUT / "summary.csv", REAL_OUT / "report.json"):
        _fresh(p)
    df.to_csv(DIAL_OUT / "dialtest.csv", index=False)
    summ = summarise(df)
    rng = np.random.default_rng(0)
    bf = boot_falls(df, rng)
    ranks = bf.rank(axis=1, ascending=False)
    summ["fall_ci_lo"] = [float(np.percentile(bf[d], 2.5)) for d in summ.dial]
    summ["fall_ci_hi"] = [float(np.percentile(bf[d], 97.5)) for d in summ.dial]
    summ["p_top3"] = [float((ranks[d] <= 3).mean()) for d in summ.dial]
    summ["rank"] = np.arange(1, len(summ) + 1)
    summ["matters"] = summ["rank"] <= 3
    sd_setting = float(df.groupby(["dial", "value"])["acc"].std().mean())
    summ.to_csv(DIAL_OUT / "summary.csv", index=False)
    plot_dial_curves(df, summ, DIAL_OUT / "dial_curves.png")
    third, fourth = summ.dial[2], summ.dial[3]
    swap34 = float((ranks[fourth] < ranks[third]).mean())
    curves = {d: g.groupby("value")["acc"].mean() for d, g in df.groupby("dial")}

    # Measurement check on fake people.
    fake = pd.read_csv(REAL_OUT / "measure_check.csv")
    meas = {}
    for k in MEASURED:
        ok = fake[f"meas_{k}"].notna()
        rho = float(spearmanr(fake.loc[ok, f"true_{k}"], fake.loc[ok, f"meas_{k}"])[0])
        err = (fake.loc[ok, f"meas_{k}"] - fake.loc[ok, f"true_{k}"])
        meas[k] = {"rho": rho, "mean_abs_err": float(err.abs().mean()), "bias": float(err.mean()),
                   "measurable": int(ok.sum()), "of": len(fake),
                   "usable": bool(rho >= 0.7 and ok.mean() >= 0.75)}
    plot_measure_check(fake, {k: v["rho"] for k, v in meas.items()}, REAL_OUT / "measure_check.png")

    # Real people: where they sit, relation to accuracy, curve read at their 10th-90th percentiles.
    real = pd.read_csv(REAL_OUT / "reality.csv")
    reality, rho_plot = {}, {}
    for k in MEASURED:
        ok = real[k].notna()
        v = real.loc[ok, k]
        r, p = spearmanr(v, real.loc[ok, "acc"])
        c = curves[k]
        direction = np.sign(np.corrcoef(c.index.values.astype(float), c.values)[0, 1])
        p10, p90 = float(v.quantile(0.1)), float(v.quantile(0.9))
        inside = float(((v >= c.index.min()) & (v <= c.index.max())).mean())
        span = abs(curve_at(c, p90) - curve_at(c, p10))
        reality[k] = {"n": int(ok.sum()), "median": float(v.median()), "p10": p10, "p90": p90,
                      "min": float(v.min()), "max": float(v.max()), "share_inside_sweep": inside,
                      "curve_at_p10": curve_at(c, p10), "curve_at_p90": curve_at(c, p90), "curve_span_real": span,
                      "rho_acc": float(r), "p_acc": float(p), "curve_direction": int(direction),
                      "verdict": "confirmed" if p < 0.05 and np.sign(r) == direction else "not confirmed"}
        rho_plot[k] = (float(r), float(p))
    plot_reality(real, df, rho_plot, REAL_OUT / "reality.png")

    rows = []
    for _, s in summ.iterrows():
        d = s.dial
        m, rr = meas.get(d), reality.get(d)
        both = bool(s.matters and m is not None and m["usable"] and rr["curve_span_real"] >= 0.05)
        rows.append({"dial": d, "rank": int(s["rank"]), "fall": float(s.fall), "matters": bool(s.matters),
                     "measurable": None if m is None else m["usable"],
                     "curve_span_real": None if rr is None else rr["curve_span_real"],
                     "breaks_and_varies": both if m is not None else None})

    old = pd.read_csv(OLD_DIAL / "summary.csv").reset_index(drop=True)
    old["rank"] = np.arange(1, len(old) + 1)
    old_real = pd.read_csv(OLD_REAL / "reality.csv")
    side = pd.DataFrame({"dial": MAIN_DIALS})
    side = side.merge(old[["dial", "rank", "fall", "best_value", "best_acc", "worst_value", "worst_acc"]]
                      .rename(columns=lambda c: c if c == "dial" else f"old_{c}"), on="dial")
    side = side.merge(summ[["dial", "rank", "fall", "best_value", "best_acc", "worst_value", "worst_acc"]]
                      .rename(columns=lambda c: c if c == "dial" else f"new_{c}"), on="dial")
    side.sort_values("new_rank").to_csv(DIAL_OUT / "old_vs_new.csv", index=False)
    old_meas = {k: float(spearmanr(*pd.read_csv(OLD_REAL / "measure_check.csv")[[f"true_{k}", f"meas_{k}"]]
                                   .dropna().T.values)[0]) for k in MEASURED}
    old_acc = {k: tuple(float(x) for x in spearmanr(old_real[k], old_real["acc"], nan_policy="omit")) for k in MEASURED}

    res = {"frozen_simulator": json.loads((DIAL_OUT / "frozen_simulator.json").read_text()),
           "typical_acc": float(df[(df.dial == "erd_depth") & (df.value == 0.5)].acc.mean()),
           "sd_across_people_per_setting": sd_setting, "swap_rank3_rank4": swap34,
           "summary": summ.to_dict("records"), "curves": {d: c.round(4).to_dict() for d, c in curves.items()},
           "per_network_curves": {d: g.groupby("value")[[c for c in g.columns if c.startswith("acc_dev")]]
                                  .mean().round(4).to_dict() for d, g in df.groupby("dial")},
           "measure_check": meas, "reality": reality, "verdicts": rows,
           "old_measure_rho": old_meas, "old_rho_acc_session2": old_acc,
           "old_vs_new": side.to_dict("records")}
    (REAL_OUT / "report.json").write_text(json.dumps(res, indent=2, default=float))
    (DIAL_OUT / "report.json").write_text(json.dumps(res, indent=2, default=float))

    print(f"Typical person: {100 * res['typical_acc']:.1f}%. SD across the 10 fake people at one setting: "
          f"{100 * sd_setting:.1f} points. Ranks 3 and 4 swap in {100 * swap34:.0f}% of bootstraps.\n")
    print("Dial test, largest fall first (new), old alongside:")
    for _, s in side.sort_values("new_rank").iterrows():
        print(f"  {LABELS[s.dial]:40s} new #{s.new_rank} {100 * s.new_fall:5.1f} pts "
              f"({100 * s.new_best_acc:.1f}% at {s.new_best_value:g} -> {100 * s.new_worst_acc:.1f}% at {s.new_worst_value:g})"
              f"   old #{s.old_rank} {100 * s.old_fall:5.1f} pts")
    print("\nFall intervals (bootstrap over fake people) and share of bootstraps in the top 3:")
    for _, s in summ.iterrows():
        print(f"  {s.dial:12s} {100 * s.fall:5.1f} [{100 * s.fall_ci_lo:.1f}, {100 * s.fall_ci_hi:.1f}]  "
              f"top 3 in {100 * s.p_top3:.0f}%  matters: {s.matters}")
    print("\nMeasurement check (fake people, set vs measured):")
    for k, m in meas.items():
        print(f"  {k:12s} rho {m['rho']:+.2f} (old {old_meas[k]:+.2f}), mean error {m['mean_abs_err']:.2f}, "
              f"bias {m['bias']:+.2f}, measurable {m['measurable']}/{m['of']}, usable {m['usable']}")
    print(f"\nReal people (session {SESSION}):")
    for k, r in reality.items():
        print(f"  {k:12s} n {r['n']}, median {r['median']:.2f}, 10-90% {r['p10']:.2f}-{r['p90']:.2f} "
              f"(min {r['min']:.2f}, max {r['max']:.2f}; {100 * r['share_inside_sweep']:.0f}% inside the sweep); curve "
              f"{100 * r['curve_at_p10']:.1f}% -> {100 * r['curve_at_p90']:.1f}% (span {100 * r['curve_span_real']:.1f} pts); "
              f"rho with accuracy {r['rho_acc']:+.2f} (p {r['p_acc']:.3f}; old {old_acc[k][0]:+.2f}) -> {r['verdict']}")
    print("\nBreaks the decoder AND varies among real people:")
    for r in rows:
        print(f"  {r['dial']:12s} {r}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--dial", required=True)
    for name in ("sweep", "fake", "real"):
        (s if name == "sweep" else sub.add_parser(name)).add_argument("--l-freq", type=float, required=True)
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "sweep":
        run_sweep(a.dial, a.l_freq)
    elif a.cmd == "fake":
        run_fake(a.l_freq)
    elif a.cmd == "real":
        run_real(a.l_freq)
    else:
        report()


if __name__ == "__main__":
    main()
