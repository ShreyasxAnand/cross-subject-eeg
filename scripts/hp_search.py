"""Hyperparameter search for Adapt v3, the mirror-twin and their shared control (pre-registered).

    python -m scripts.hp_search run --stage results/jobs/hp/stage1.json --folds dev0,dev2,dev4 --seeds 0 --parallel 3
    python -m scripts.hp_search one --arm twin --fold dev0 --seed 0 --hp '{"lr": 0.003}' --out <dir>
    python -m scripts.hp_search summary --stage results/jobs/hp/stage1.json --folds dev0,dev2,dev4 --seeds 0
    python -m scripts.hp_search curves --stage results/jobs/hp/stage1.json --folds dev0,dev2,dev4 --seeds 0 --name lr
    python -m scripts.hp_search confirm          # tuned against default on the test people -> results/hp/confirm/

Arms (aligned input, exactly the stored runs' data): `v3_off` (EEGNet + alignment, the control), `v3` (Adapt v3),
`twin` (mirror-twin). A stage file is a JSON list of configurations {"tag": name, "arms": [...], "hp": {...}}; hp
overrides TrainConfig fields (lr, batch_size, weight_decay, epochs, patience) or EEGNetBackbone arguments
(drop_prob, F1, D, ...). {} is the stored runs' setting. Every search job also logs the validation loss and the
evaluation-mode loss of every 4th training trial per epoch (train_eval_stride 4), which changes no weight.

Output per job: results/jobs/hp/<tag>/<arm>/<fold>_seed<seed>/ (the arm's usual files); logs in results/jobs/hp/logs/.
`summary` prints validation numbers only unless --show-test is given: configurations are chosen on the validation
people; the test people are read once, by `confirm`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results/jobs/hp")
OUT = Path("results/hp")
ARMS = ("v3_off", "v3", "twin")
STRIDE = 4                    # training trials read in evaluation mode for the loss curves: every 4th
SMOOTH = 5                    # epochs in the moving average of the validation accuracy (selection metric)
STORED = {"v3_off": Path("results/jobs/adapt_v3/v3_off"), "v3": Path("results/jobs/adapt_v3/v3"),
          "twin": Path("results/jobs/twin/twin")}             # the default-setting runs, 6 folds x 3 seeds


def job_dir(tag: str, arm: str, fold: str, seed: int) -> Path:
    return ROOT / tag / arm / f"{fold}_seed{seed}"


def load_stage(path) -> list[dict]:
    cfgs = json.loads(Path(path).read_text())
    for c in cfgs:
        bad = [a for a in c.get("arms", ARMS) if a not in ARMS]
        if bad or "/" in c["tag"]:
            raise SystemExit(f"bad configuration {c}")
        c.setdefault("arms", list(ARMS))
        c.setdefault("hp", {})
    if len({c["tag"] for c in cfgs}) != len(cfgs):
        raise SystemExit("duplicate tags in the stage file")
    return cfgs


def jobs_of(cfgs: list[dict], folds: list[str], seeds: list[int]) -> list[tuple]:
    """(tag, arm, fold, seed, hp), ordered seed, fold, configuration, arm: every configuration advances together."""
    return [(c["tag"], a, f, s, c["hp"]) for s in seeds for f in folds for c in cfgs for a in c["arms"]]


def run(jobs: list[tuple], n_parallel: int, stagger: float = 5.0) -> dict:
    todo = [j for j in jobs if not (job_dir(*j[:4]) / "result.json").exists()]
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} jobs: {len(jobs) - len(todo)} already done, {len(todo)} to run, {n_parallel} at a time",
          flush=True)
    running, done, failed, t_last = {}, [], [], -1e9
    while todo or running:
        while todo and len(running) < n_parallel and time.time() - t_last >= stagger:
            tag, arm, fold, seed, hp = job = todo.pop(0)
            name = f"{tag}__{arm}_{fold}_seed{seed}"
            log = open(ROOT / "logs" / f"{name}.log", "a")
            log.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} start {name} hp {hp}\n")
            log.flush()
            cmd = [sys.executable, "-m", "scripts.hp_search", "one", "--arm", arm, "--fold", fold, "--seed", str(seed),
                   "--hp", json.dumps({"train_eval_stride": STRIDE, **hp}), "--out", str(job_dir(tag, arm, fold, seed))]
            running[name] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, time.time(), job)
            t_last = time.time()
            print(f"  start {name}", flush=True)
        for name, (p, log, t0, job) in list(running.items()):
            if p.poll() is not None:
                ok = p.returncode == 0 and (job_dir(*job[:4]) / "result.json").exists()
                log.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} exit {p.returncode}\n")
                log.close()
                (done if ok else failed).append(name)
                print(f"  {'done' if ok else 'FAILED'} {name} ({time.time() - t0:.0f} s)", flush=True)
                del running[name]
        time.sleep(1.0)
    print(f"finished: {len(done)} done, {len(failed)} failed {failed}", flush=True)
    return {"done": done, "failed": failed}


def one(arm: str, fold: str, seed: int, hp: dict, out: Path):
    if arm == "twin":
        from scripts.twin import train_twin
        train_twin(fold, seed, 5.0, out, hp=hp)
    else:
        from scripts.adapt_v3 import train_v3
        train_v3(arm, fold, seed, 5.0, out, hp=hp)


# reading the runs (validation side)

def smooth_peak(v, k: int = SMOOTH) -> float:
    """Peak of the k-epoch moving average of a validation-accuracy curve (the plain mean if shorter than k)."""
    v = np.asarray(v, dtype=np.float64)
    return float(v.mean()) if len(v) < k else float(np.convolve(v, np.ones(k) / k, mode="valid").max())


def read_run(d: Path, show_test: bool = False) -> dict:
    r = json.loads((d / "result.json").read_text())
    h = pd.DataFrame(json.loads((d / "history.json").read_text()))
    b = int(r["best"]["epoch"])
    row = {"epochs": len(h), "best_epoch": b, "val_acc": 100 * r["best"]["val_acc"],
           "val_acc_smooth": 100 * smooth_peak(h.val_acc), "fit_s": r["fit_s"],
           "train_loss_end": float(h.train_loss.iloc[-1])}
    if "val_loss" in h:
        row.update({"val_loss_min": float(h.val_loss.min()), "val_loss_at_best": float(h.val_loss[b]),
                    "val_loss_min_epoch": int(h.val_loss.idxmin()), "val_loss_end": float(h.val_loss.iloc[-1])})
    if "train_eval_loss" in h:
        row.update({"train_eval_loss_at_best": float(h.train_eval_loss[b]),
                    "train_eval_acc_at_best": 100 * float(h.train_eval_acc[b]),
                    "train_eval_loss_end": float(h.train_eval_loss.iloc[-1]),
                    "gap_at_best": float(h.val_loss[b] - h.train_eval_loss[b])})
    if show_test:
        row["test_acc"] = 100 * r["test_acc"]
    return row


def table(cfgs, folds, seeds, show_test: bool = False) -> pd.DataFrame:
    rows = []
    for c in cfgs:
        for a in c["arms"]:
            for f in folds:
                for s in seeds:
                    d = job_dir(c["tag"], a, f, s)
                    if c["tag"] == "base" and not c["hp"] and not (d / "result.json").exists():
                        d = STORED[a] / f"{f}_seed{s}"       # the same run, stored without the loss logging
                    if (d / "result.json").exists():
                        rows.append({"tag": c["tag"], "arm": a, "fold": f, "seed": s, **read_run(d, show_test)})
    return pd.DataFrame(rows)


def summary(cfgs, folds, seeds, base: str = "base", show_test: bool = False, base_stage: str | None = None):
    df = table(cfgs, folds, seeds, show_test)
    if base not in set(df.tag) and base_stage:
        df = pd.concat([table([c for c in load_stage(base_stage) if c["tag"] == base], folds, seeds, show_test), df])
    n_expected = len(folds) * len(seeds)
    cols = ["val_acc_smooth", "val_acc", "val_loss_min", "train_eval_loss_at_best", "gap_at_best",
            "train_eval_acc_at_best", "best_epoch", "epochs", "fit_s"] + (["test_acc"] if show_test else [])
    out = []
    for (arm, tag), g in df.groupby(["arm", "tag"], sort=False):
        r = {"arm": arm, "tag": tag, "runs": len(g), **{c: g[c].mean() for c in cols if c in g}}
        b = df[(df.arm == arm) & (df.tag == base)]
        m = g.merge(b, on=["fold", "seed"], suffixes=("", "_base"))
        if len(m) and tag != base:
            d = m.val_acc_smooth - m.val_acc_smooth_base
            r.update({"d_smooth_vs_base": d.mean(), "runs_higher": int((d > 0).sum()), "paired": len(m)})
            if "val_loss_min" in m:
                r["d_val_loss_vs_base"] = (m.val_loss_min - m.val_loss_min_base).mean()
        r["complete"] = len(g) == n_expected
        out.append(r)
    t = pd.DataFrame(out).sort_values(["arm", "tag"], kind="stable")
    pd.set_option("display.width", 260)
    print(t.round(3).to_string(index=False))
    return df, t


# confirmation on the test people

def confirm(chosen: dict, folds, seeds, out: Path = OUT / "confirm"):
    """chosen: {arm: tag}. Tuned runs (results/jobs/hp/<tag>/<arm>/) against the stored default runs, test people,
    trials 21-200, the project's decision rule (scripts.adapt_v1_compare.compare: mean over people of the seed-mean
    accuracy, 95% bootstrap over people, "better" needs +1 point and an interval above 0)."""
    from scripts.adapt_v1_compare import compare as rule
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for arm, tag in chosen.items():
        for f in folds:
            for s in seeds:
                for lab, d in ((arm, STORED[arm] / f"{f}_seed{s}"), (f"{arm}_tuned", job_dir(tag, arm, f, s))):
                    if not (d / "result.json").exists():
                        raise SystemExit(f"missing finished job {d}")
                    ps = pd.read_csv(d / "per_subject.csv")
                    assert (ps.n_trials == 180).all(), d
                    rows.append(ps.assign(label=lab, seed=s, fold=f)[["label", "seed", "fold", "subject", "acc"]])
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(out / "per_subject_all.csv", index=False)
    t = df.pivot_table(index="subject", columns="label", values="acc")           # seed means per person
    t["fold"] = df.groupby("subject").fold.first()
    assert len(t) == 54 and t.notna().all().all()
    t.to_csv(out / "per_person_seedmean.csv")
    arms = list(chosen)
    pairs = [(f"{a}_tuned", a) for a in arms]
    pairs += [(f"{a}_tuned", "v3_off_tuned") for a in arms if a != "v3_off" and "v3_off" in chosen]
    pairs += [(a, "v3_off") for a in arms if a != "v3_off" and "v3_off" in chosen]
    comps = []
    for a, b in pairs:
        c = rule(t, a, b)
        sd = df[df.label == a].pivot_table(index="subject", columns="seed", values="acc") \
            - df[df.label == b].pivot_table(index="subject", columns="seed", values="acc")
        c["per_seed"] = [round(float(x), 3) for x in (sd.mean() * 100).values]
        comps.append(c)
    cp = pd.DataFrame(comps)
    cp.to_csv(out / "comparisons.csv", index=False)
    acc = (df.groupby(["label", "seed"]).acc.mean().unstack("seed") * 100)
    acc["mean"] = t.drop(columns="fold").mean() * 100
    acc.to_csv(out / "arms_table.csv")
    (out / "chosen.json").write_text(json.dumps(chosen, indent=1))
    pd.set_option("display.width", 260)
    print(acc.round(2).to_string())
    print()
    print(cp[["comparison", "mean_diff_pts", "ci_lo", "ci_hi", "verdict", "people_higher", "people_lower",
              "fold_mean_diff_pts", "folds_favouring", "per_seed"]].round(3).to_string(index=False))
    return df, cp


def _list(s: str, cast=str):
    return [cast(x) for x in s.split(",") if x]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "summary", "curves"):
        p = sub.add_parser(name)
        p.add_argument("--stage", required=True, help="JSON list of configurations")
        p.add_argument("--folds", default="dev0,dev2,dev4")
        p.add_argument("--seeds", default="0")
        if name == "run":
            p.add_argument("--parallel", type=int, default=3)
        if name == "summary":
            p.add_argument("--base", default="base")
            p.add_argument("--base-stage", help="stage file that holds the base configuration, if not this one")
            p.add_argument("--show-test", action="store_true", help="confirmation only: also print test accuracy")
        if name == "curves":
            p.add_argument("--name", required=True, help="figure name: results/hp/curves_<name>_<arm>.png")
            p.add_argument("--tags", help="configurations to draw, in order (default: all of the stage)")
            p.add_argument("--base-stage")
    o = sub.add_parser("one")
    o.add_argument("--arm", choices=ARMS, required=True)
    o.add_argument("--fold", required=True)
    o.add_argument("--seed", type=int, required=True)
    o.add_argument("--hp", default="{}")
    o.add_argument("--out", required=True)
    c = sub.add_parser("confirm")
    c.add_argument("--chosen", required=True, help='JSON {arm: tag}')
    c.add_argument("--folds", default="dev0,dev1,dev2,dev3,dev4,dev5")
    c.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    if args.cmd == "one":
        one(args.arm, args.fold, args.seed, json.loads(args.hp), Path(args.out))
        return
    folds, seeds = _list(args.folds), _list(args.seeds, int)
    if args.cmd == "confirm":
        confirm(json.loads(args.chosen), folds, seeds)
        return
    cfgs = load_stage(args.stage)
    if args.cmd == "run":
        res = run(jobs_of(cfgs, folds, seeds), args.parallel)
        sys.exit(1 if res["failed"] else 0)
    if args.cmd == "summary":
        summary(cfgs, folds, seeds, args.base, args.show_test, args.base_stage)
    else:
        from scripts.hp_curves import draw
        if args.base_stage:
            cfgs = [c for c in load_stage(args.base_stage) if c["tag"] == "base"] + cfgs
        if args.tags:
            by = {c["tag"]: c for c in cfgs}
            cfgs = [by[t] for t in _list(args.tags)]
        draw(cfgs, folds, seeds, args.name)


if __name__ == "__main__":
    main()
