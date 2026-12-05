"""Plain-input batch. Pre-registered.

    python -m scripts.run_jobs run --name plain --arms plain_off,plain_twin,plain_v3 --folds dev0-dev5 --seeds 0-2 \
        --l-freq 5.0 --parallel 3
    python -m scripts.plain_input mirror     # evaluation only: d(x) and d(Px) of the plain_off networks
    python -m scripts.plain_input rescore-v1 # evaluation only: the stored Adapt v1 networks on trials 21-200
    python -m scripts.plain_input compare    # arms table, the rule, controls -> results/plain/
    python -m scripts.plain_input dreyer     # evaluation only: the arms on Dreyer2023 -> results/dreyer2023/post_hoc/

Arms (the stored aligned arms v3_off, v3 and twin with the whitening step removed, nothing else changed):
  plain_off   our EEGNet backbone on the plain input (the matched control; arm A with early stopping on trials 21-200)
  plain_v3    the same + the Adapt v3 reader of the recording's earlier unlabelled trials
  plain_twin  the mirror-twin EEGNet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

JOBS = Path("results/jobs/plain")
OUT = Path("results/plain")
FOLDS = [f"dev{k}" for k in range(6)]
SEEDS = (0, 1, 2)
N_REF = 20
STORED = {"A": Path("results/adapt_v2/rescored/real"), "T": Path("results/jobs/dial_adapt/dial"),
          "v3_off": Path("results/jobs/adapt_v3/v3_off"), "v3": Path("results/jobs/adapt_v3/v3"),
          "twin": Path("results/jobs/twin/twin")}
NEW = ("plain_off", "plain_twin", "plain_v3")
PRIMARY = [("plain_twin", "plain_off"), ("plain_v3", "plain_off")]
SECONDARY = [("plain_off", "A"), ("plain_twin", "A"), ("plain_v3", "A"), ("T", "A"),
             ("v3_off", "plain_off"), ("v3", "plain_v3"), ("twin", "plain_twin"),
             ("twin", "v3_off"), ("v3", "v3_off"), ("plain_twin", "plain_v3")]
CONTROLS = [("plain_v3", "plain_v3_swap"), ("plain_v3", "plain_v3_neutral")]
MIRROR = [("plain_off_tta", "plain_off"), ("plain_twin", "plain_off_tta")]
V1_JOBS = Path("results/jobs/adapt/adapt")              # Adapt v1 (arm D), stored; scored on all 200 trials
V1_RESCORED = OUT / "v1_rescored.csv"
DREYER_OUT = Path("results/dreyer2023/post_hoc")
DREYER_ARMS = {"v3_off": STORED["v3_off"], "twin": STORED["twin"], "plain_off": JOBS / "plain_off",
               "plain_twin": JOBS / "plain_twin", "v3": STORED["v3"], "plain_v3": JOBS / "plain_v3"}
DREYER_ANCHORS = {"A": Path("results/jobs/adapt/real"), "Brun": Path("results/jobs/adapt/ea")}
DREYER_PAIRS = [("twin", "v3_off", "primary"), ("plain_twin", "plain_off", "secondary"),
                ("v3", "v3_off", "secondary"), ("plain_v3", "plain_off", "secondary"),
                ("v3_off", "plain_off", "descriptive"), ("twin", "plain_off", "descriptive"),
                ("plain_off", "A", "bridge"), ("v3_off", "Brun", "bridge")]


# dev folds

def load_all() -> pd.DataFrame:
    cols = ["seed", "fold", "subject", "acc", "label"]
    rows = []
    for lab, root in {**STORED, **{a: JOBS / a for a in NEW}}.items():
        for f in FOLDS:
            for s in SEEDS:
                d = root / f"{f}_seed{s}"
                if lab in NEW and not (d / "result.json").exists():
                    raise SystemExit(f"missing finished job {d}")
                ps = pd.read_csv(d / "per_subject.csv")
                assert (ps.n_trials == 180).all() and len(ps) == 9, d
                rows.append(ps.assign(label=lab, seed=s, fold=f)[cols])
                if lab == "plain_v3":
                    for c, name in (("acc_swap", "swap"), ("acc_neutral", "neutral"), ("acc_sub", "sub"),
                                    ("acc_sub_base", "sub_base"), ("acc_zero", "zero")):
                        rows.append(ps.assign(acc=ps[c], label=f"plain_v3_{name}", seed=s, fold=f)[cols])
    if V1_RESCORED.exists():                       # Adapt v1, rescored on trials 21-200 (rescore_v1)
        v1 = pd.read_csv(V1_RESCORED)
        assert (v1.n_trials == 180).all() and len(v1) == 162
        rows.append(v1.assign(label="v1")[cols])
    return pd.concat(rows, ignore_index=True)


def rescore_v1():
    """Evaluation only: the 18 stored Adapt v1 networks (arm D: plain input, rest spectra) on trials 21-200 of each
    test person. Check first: all 200 trials must give the stored per-person accuracy."""
    import torch

    from eegproj.checkpoint import load_checkpoint
    from eegproj.data import PreprocConfig, load_subject
    from eegproj.folds import ALL_SUBJECTS, dev_folds
    from eegproj.rest_features import full_features
    from eegproj.train import get_device
    device = get_device()
    pre = PreprocConfig(l_freq=5.0)
    folds = {f.name: f for f in dev_folds(ALL_SUBJECTS, n_val=5)}
    rows, off = [], []
    for f in FOLDS:
        people = {u: load_subject(u, pre, "cache")["2"] for u in folds[f].test}
        feats = {u: full_features(d["rest"], pre.sfreq) for u, d in people.items()}
        for seed in SEEDS:
            d0 = V1_JOBS / f"{f}_seed{seed}"
            model, scaler, meta = load_checkpoint(d0 / "ckpt.pt", device)
            assert meta["arm"] == "adapt" and sorted(meta["test"]) == sorted(folds[f].test)
            m_, s_ = np.asarray(meta["rest_mean"], np.float32), np.asarray(meta["rest_std"], np.float32)
            stored = pd.read_csv(d0 / "per_subject.csv").set_index("subject").acc
            model.eval()
            for u, d in people.items():
                x = torch.from_numpy(scaler.transform(d["X"])).to(device)
                r = torch.from_numpy((feats[u] - m_) / s_)[None].to(device).expand(len(x), -1, -1)
                with torch.no_grad():
                    ok = (model({"x": x, "rest": r}).argmax(1).cpu().numpy() == d["y"])
                off.append(abs(round((ok.mean() - stored[u]) * len(ok))))
                rows.append({"seed": seed, "fold": f, "subject": int(u), "acc": float(ok[N_REF:].mean()),
                             "n_trials": int(len(ok) - N_REF), "acc_all200": float(ok.mean())})
        del people
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(V1_RESCORED, index=False)
    off = np.array(off)
    assert off.max() <= 1, f"all-200 accuracies do not reproduce: {off.max()} trials"
    print(f"Adapt v1: {len(df)} network x person accuracies; all 200 trials identical to the stored ones in "
          f"{int((off == 0).sum())}, off by one trial in {int((off == 1).sum())}; all 200: "
          f"{df.groupby('subject').acc_all200.mean().mean() * 100:.2f}%; trials 21-200: "
          f"{df.groupby('subject').acc.mean().mean() * 100:.2f}%")


def mirror():
    """Evaluation only: every plain_off network on its test trials and on the mirrored trials (the trial mirrored
    before the checkpoint's own scaler, as results/novel_net/m8_mirror_nets.py did for the aligned networks)."""
    import torch

    from eegproj.channels import mirror_index
    from eegproj.checkpoint import load_checkpoint
    from eegproj.data import PreprocConfig
    from eegproj.folds import ALL_SUBJECTS, dev_folds
    from eegproj.train import get_device
    from scripts.adapt_v3 import build, dataset, logits_of
    device = get_device()
    m = torch.as_tensor(mirror_index(), device=device)
    folds = {f.name: f for f in dev_folds(ALL_SUBJECTS, n_val=5)}
    out, worst = [], 0.0
    for f in FOLDS:
        for s in SEEDS:
            d = JOBS / "plain_off" / f"{f}_seed{s}"
            model, scaler, meta = load_checkpoint(d / "ckpt.pt", device)
            assert meta["plain"] and meta["arm"] == "plain_off"
            data = build("v3_off", folds[f], PreprocConfig(l_freq=5.0), device, scaler=scaler, with_train=False,
                         plain=True)
            te = dataset(data, data["te_rows"])
            mean = torch.as_tensor(np.asarray(scaler.mean_), device=device, dtype=torch.float32)
            std = torch.as_tensor(np.asarray(scaler.std_), device=device, dtype=torch.float32)
            Xm = ((te.X * std + mean).index_select(1, m) - mean) / std
            lo = logits_of(model, te, device)
            lm = logits_of(model, dataset(data, data["te_rows"], X=Xm), device)
            p = pd.DataFrame({"fold": f, "seed": s, "subject": te.subject.cpu().numpy(),
                              "trial": (data["pos"][data["te_rows"]] + 1).cpu().numpy(), "y": te.y.cpu().numpy(),
                              "d": (lo[:, 1] - lo[:, 0]).cpu().numpy(), "d_mirror": (lm[:, 1] - lm[:, 0]).cpu().numpy()})
            old = pd.read_csv(d / "preds.csv.gz")
            assert (old.subject.values == p.subject.values).all() and (old.trial.values == p.trial.values).all()
            worst = max(worst, float(np.abs(old.d.values - p.d.values).max()))
            assert ((p.d > 0).astype(int).values == old.pred.values).mean() > 0.999, d
            out.append(p)
            del data
    OUT.mkdir(parents=True, exist_ok=True)
    P = pd.concat(out, ignore_index=True)
    P.to_csv(OUT / "mirror_preds.csv.gz", index=False)
    print(f"plain_off: {len(P)} trials on {len(out)} networks; largest change of the stored decision value {worst:.2e}; "
          f"correlation of d(x) with -d(Px) {np.corrcoef(P.d, -P.d_mirror)[0, 1]:.3f}")


def compare():
    from scripts.adapt_v2_compare import arms_table, hierarchical, person_table
    from scripts.adapt_v1_compare import compare as rule
    from scripts.eval_checks import crossed_seed_ci
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    df = load_all()
    mp = OUT / "mirror_preds.csv.gz"
    pairs = [("primary", PRIMARY), ("secondary", SECONDARY), ("control", CONTROLS)]
    if mp.exists():                                   # test-time mirror on the plain_off networks
        M = pd.read_csv(mp)
        M["ok"] = ((M.d - M.d_mirror) > 0) == (M.y == 1)
        tta = M.groupby(["seed", "fold", "subject"]).ok.mean().rename("acc").reset_index().assign(label="plain_off_tta")
        df = pd.concat([df, tta[df.columns]], ignore_index=True)
        pairs.append(("mirror", MIRROR))
    df.to_csv(OUT / "per_subject_all.csv", index=False)
    if "v1" in set(df.label):
        pairs.append(("v1", [("v1", "A"), ("v1", "plain_off")]))
    labels = [x for x in ["A", "v1", "T", "plain_off", "plain_off_tta", "plain_twin", "plain_v3", "plain_v3_swap",
                          "plain_v3_neutral", "v3_off", "v3", "twin"] if x in set(df.label)]
    t = person_table(df)
    assert len(t) == 54 and t[labels].notna().all().all()
    t.to_csv(OUT / "per_person_seedmean.csv")
    at = arms_table(df, t, labels)
    at.to_csv(OUT / "arms_table.csv", index=False)
    t_seed = {lab: df[df.label == lab].pivot_table(index="subject", columns="seed", values="acc") for lab in labels}
    comps = []
    for kind, pp in pairs:
        for a, b in pp:
            c = rule(t, a, b)                           # fresh rng(0) per comparison
            c["kind"] = kind
            c["hier_ci"] = hierarchical(df, a, b)
            c["crossed_seed_ci"] = crossed_seed_ci(t_seed, a, b, t["fold"])
            c["per_seed"] = [float(x) for x in ((t_seed[a] - t_seed[b]).mean() * 100).values]
            t29 = t.drop(index=29) if 29 in t.index else t
            c29 = rule(t29, a, b)
            c["without_s29"] = [c29["mean_diff_pts"], c29["ci_lo"], c29["ci_hi"]]
            comps.append(c)
    cp = pd.DataFrame(comps)
    cp.to_csv(OUT / "comparisons.csv", index=False)

    runs = []
    for arm in NEW:
        for f in FOLDS:
            for s in SEEDS:
                r = json.loads((JOBS / arm / f"{f}_seed{s}" / "result.json").read_text())
                ck = r["checks"]
                runs.append({"arm": arm, "fold": f, "seed": s, "test_acc": r["test_acc"], "best_epoch": r["best"]["epoch"],
                             "val_acc": r["best"]["val_acc"], "epochs_run": r["epochs_run"], "fit_s": r["fit_s"],
                             "val_reproduced": ck["val_reproduced"], "a_epochs_compared": ck.get("b_epochs_compared"),
                             "a_epochs_equal": ck.get("b_epochs_equal"), "a_max_abs_diff": ck.get("b_max_abs_diff"),
                             "odd_max_abs": ck.get("odd_max_abs"),
                             "parameters": (r["parameters"]["total"] if isinstance(r["parameters"], dict)
                                            else r["parameters"])})
                if arm == "plain_off":                 # arm A's stored run: same training, other early-stopping set
                    a = json.loads((Path("results/jobs/adapt/real") / f"{f}_seed{s}" / "result.json").read_text())
                    runs[-1].update({"a_best_epoch": a["best"]["epoch"], "a_epochs_run": a["epochs_run"]})
    runs = pd.DataFrame(runs)
    runs.to_csv(OUT / "runs.csv", index=False)

    say("Plain-input batch: accuracy (%), trials 21-200 of session 2, 54 people, 3 seeds, 6 dev folds")
    say(at[["arm", "mean", "median", "sd_people", "below_70", "seed0", "seed1", "seed2"] + FOLDS].round(2).to_string(index=False))
    say()
    say("Comparisons: mean over people of the per-person seed-mean difference [95% bootstrap over people]; rule: better "
        "if >= +1 and interval > 0, worse if <= -1 and interval < 0")
    for _, c in cp.iterrows():
        say(f"  {c.kind:9s} {c.comparison:28s} {c.mean_diff_pts:+.2f} [{c.ci_lo:+.2f}, {c.ci_hi:+.2f}]  {c.verdict:24s} "
            f"higher {c.people_higher} lower {c.people_lower} equal {c.people_equal}; folds favouring {c.folds_favouring}/6, "
            f"Wilcoxon p {c.fold_wilcoxon_p:.3f}; hierarchical [{c.hier_ci[0]:+.2f}, {c.hier_ci[1]:+.2f}]; per seed "
            f"{', '.join(f'{x:+.2f}' for x in c.per_seed)}; without subject 29 {c.without_s29[0]:+.2f} "
            f"[{c.without_s29[1]:+.2f}, {c.without_s29[2]:+.2f}]")
    say()
    for arm, g in runs.groupby("arm", sort=False):
        say(f"{arm}: {len(g)} runs; parameters {sorted(set(g.parameters))}; validation reproduced {int(g.val_reproduced.sum())} "
            f"of {len(g)}; best epoch median {g.best_epoch.median():.0f} (range {g.best_epoch.min()}-{g.best_epoch.max()}); "
            f"epochs run mean {g.epochs_run.mean():.1f}; fit {g.fit_s.mean():.0f} s per run")
    off = runs[runs.arm == "plain_off"]
    say(f"plain_off against arm A's stored training: epochs compared {int(off.a_epochs_compared.sum())}, equal "
        f"{int(off.a_epochs_equal.sum())}, largest difference of the training loss {off.a_max_abs_diff.max():.1e}; "
        f"same best epoch as A in {int((off.best_epoch == off.a_best_epoch).sum())} of {len(off)} runs")
    lk = t["plain_v3_sub"] - t["plain_v3_sub_base"]
    say(f"plain_v3 leak control (another scored trial's signal, the original trial's memory and label): excess over its "
        f"own base {lk.mean() * 100:+.2f} points; zero signal {t['plain_v3_zero'].mean() * 100:.2f}%")
    (OUT / "compare.log").write_text("\n".join(lines) + "\n")


# Dreyer2023 (evaluation only)

def dreyer_inputs(X: np.ndarray, sfreq: float) -> dict:
    """One Dreyer person, all trials in recording order -> the two inputs before any scaler."""
    from scripts.adapt_v3 import prepare
    return {"plain": np.asarray(X, np.float32), "aligned": prepare(X, sfreq, False, causal=True)}


def dreyer_predict(model, scaler, inp: np.ndarray, device) -> np.ndarray:
    """Predictions for trials 21.. of one person; `inp` = all trials of the arm's input, in recording order."""
    import torch

    from eegproj.models.adapt3 import MemoryBank
    from eegproj.train import TrialDataset
    from scripts.adapt_v3 import logits_of
    X = torch.from_numpy(scaler.transform(inp)).to(device)
    n = len(X)
    rows = torch.arange(N_REF, n, device=device)
    zeros = torch.zeros(n - N_REF, dtype=torch.long, device=device)
    if getattr(model, "conditioning", False):                  # Adapt v3: its memory is this person's earlier trials
        model.attach_bank(MemoryBank(X, n))
        model.refresh_eval()
    ds = TrialDataset.from_tensors(X[N_REF:], zeros, zeros, {"row": rows})
    if getattr(model, "takes_batch", False):
        return logits_of(model, ds, device).argmax(1).cpu().numpy()
    with torch.no_grad():
        model.eval()
        return model(ds.X).argmax(1).cpu().numpy()


def dreyer(arms: list[str]):
    from eegproj.checkpoint import load_checkpoint
    from eegproj.data import PreprocConfig
    from eegproj.train import get_device
    device = get_device()
    pre = PreprocConfig(l_freq=5.0)
    prep = pd.read_csv("results/dreyer2023/preprocess.csv")
    subjects = prep[prep.ok].subject.astype(int).tolist()
    inputs, ys = {}, {}
    for s in subjects:
        z = np.load(Path("cache/dreyer") / f"dreyer_s{s:02d}_{pre.tag()}.npz")
        inputs[s], ys[s] = dreyer_inputs(z["X"], pre.sfreq), z["y"][N_REF:]
    roots = {**DREYER_ANCHORS, **DREYER_ARMS}
    DREYER_OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for lab in arms:
        for f in FOLDS:
            for seed in SEEDS:
                model, scaler, meta = load_checkpoint(roots[lab] / f"{f}_seed{seed}" / "ckpt.pt", device)
                assert meta["preproc"]["l_freq"] == 5.0 and meta["preproc"]["tmin"] == 0.5
                kind = "plain" if (lab == "A" or meta.get("plain")) else "aligned"
                for s in subjects:
                    p = dreyer_predict(model, scaler, inputs[s][kind], device)
                    rows.append({"method": lab, "fold": f, "seed": seed, "subject": s, "input": kind,
                                 "acc": float((p == ys[s]).mean()), "n_trials": int(len(p))})
        print(lab, "scored", flush=True)
        pd.DataFrame(rows).to_csv(DREYER_OUT / f"scores_{lab}.csv", index=False)
        rows = []


def dreyer_analyse():
    from scripts.dreyer_test import rule
    sc = pd.concat([pd.read_csv(p) for p in sorted(DREYER_OUT.glob("scores_*.csv"))], ignore_index=True)
    sc.to_csv(DREYER_OUT / "scores.csv", index=False)
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    old = pd.read_csv("results/dreyer2023/scores.csv")                # the pre-registered final test's stored scores
    key = ["fold", "seed", "subject"]
    for lab in ("A", "Brun"):
        if lab in set(sc.method):
            j = sc[sc.method == lab].merge(old[old.method == lab], on=key, suffixes=("", "_old"), validate="one_to_one")
            trials = np.round(np.abs(j.acc - j.acc_old) * j.n_trials)
            say(f"anchor {lab}: {len(j)} network x person accuracies; identical {int((trials == 0).sum())}; "
                f"largest difference {int(trials.max())} trial(s)")
    t = sc.groupby(["subject", "method"]).acc.mean().unstack("method") * 100
    t.to_csv(DREYER_OUT / "per_person.csv")
    say()
    say(f"Dreyer2023, {len(t)} people, trials after the first 20, per person the mean over the arm's 18 networks")
    for m in t.columns:
        say(f"  {m:11s} mean {t[m].mean():6.2f}  median {t[m].median():6.2f}  SD {t[m].std():5.2f}  below 70%: {int((t[m] < 70).sum())}")
    say()
    comps = []
    for a, b, kind in DREYER_PAIRS:
        if a in t and b in t:
            c = {"comparison": f"{a} vs {b}", "kind": kind, **rule((t[a] - t[b]).values)}
            net = sc[sc.method.isin([a, b])].pivot_table(index=key, columns="method", values="acc")
            per_net = ((net[a] - net[b]) * 100).groupby(["fold", "seed"]).mean()
            c["networks_favouring"] = int((per_net > 0).sum())
            c["per_network_range"] = [float(per_net.min()), float(per_net.max())]
            comps.append(c)
            say(f"  {kind:11s} {c['comparison']:24s} {c['mean_diff_pts']:+.2f} [{c['ci_lo']:+.2f}, {c['ci_hi']:+.2f}]  "
                f"{c['verdict']:24s} higher {c['people_higher']} lower {c['people_lower']} equal {c['people_equal']}; "
                f"network pairs favouring {c['networks_favouring']}/18 ({per_net.min():+.2f} to {per_net.max():+.2f})")
    pd.DataFrame(comps).to_csv(DREYER_OUT / "comparisons.csv", index=False)
    (DREYER_OUT / "analysis.log").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("mirror")
    sub.add_parser("rescore-v1")
    sub.add_parser("compare")
    d = sub.add_parser("dreyer")
    d.add_argument("--arms", default="A,Brun,v3_off,twin,plain_off,plain_twin")
    sub.add_parser("dreyer-analyse")
    args = ap.parse_args()
    if args.cmd == "mirror":
        mirror()
    elif args.cmd == "rescore-v1":
        rescore_v1()
    elif args.cmd == "compare":
        compare()
    elif args.cmd == "dreyer":
        dreyer(args.arms.split(","))
    else:
        dreyer_analyse()


if __name__ == "__main__":
    main()
