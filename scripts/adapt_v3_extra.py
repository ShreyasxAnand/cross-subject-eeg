"""Adapt v3: the analyses added before the batch. Reads the stored per-trial predictions only; no GPU.

    python -m scripts.adapt_v3_extra        # -> results/adapt_v3/extra/

1. Net of the leak control, for v3 and v3_band: (arm - v3_off), (own memory - no memory) and (own memory - another
   person's memory), each minus the leak excess (substituted signal: accuracy against the original labels minus the
   same for the substituted trials' own-memory predictions). Per person (seed means), points, 95% bootstrap over
   people (10,000 resamples, fresh numpy seed 0), the usual rule.
2. Own vs another person's memory, split by whether the donor has the same label order on trials 21-200.
3. Position lean (exploratory): given the true label, how much more often is the prediction 'right' at positions
   where most of the fold's training people had 'right' in session 1 than at positions where most had 'left'?
   Per person (the 3 seeds pooled), people with all four cells only; A, Brun, v3_off, v3, v3_band.
4. Accuracy by block of 20 trials (descriptive).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.adapt_v3 import CHEAP, FOLDS, JOBS, OUT, SEEDS

N_BOOT = 10_000


def boot(d) -> tuple[float, float, float]:
    """Mean and 95% bootstrap interval over people, as scripts/adapt_v1_compare.compare draws it."""
    d = np.round(np.asarray(d, dtype=np.float64), 9)
    rng = np.random.default_rng(0)
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def verdict(m: float, lo: float, hi: float) -> str:
    return "better" if (m >= 1.0 and lo > 0) else "worse" if (m <= -1.0 and hi < 0) else "no detectable difference"


def load_preds(jobs: Path, folds, seeds) -> pd.DataFrame:
    """Per-trial predictions of the three arms, with fold and seed."""
    rows = []
    for arm in ("v3_off", "v3", "v3_band"):
        for f in folds:
            for s in seeds:
                rows.append(pd.read_csv(jobs / arm / f"{f}_seed{s}" / "preds.csv.gz").assign(label=arm, fold=f, seed=s))
    return pd.concat(rows, ignore_index=True)


def person_acc(pr: pd.DataFrame, col: str) -> pd.Series:
    """Accuracy of prediction column `col` per (label, subject), mean over seeds, in %."""
    ok = (pr[col] == pr.y)
    return ok.groupby([pr.label, pr.subject, pr.seed]).mean().groupby(level=[0, 1]).mean() * 100


def net_of_leak(pr: pd.DataFrame) -> pd.DataFrame:
    own = person_acc(pr, "pred")
    out = []
    for arm in ("v3", "v3_band"):
        g = pr[pr.label == arm]
        a = {c: person_acc(g, c)[arm] for c in ("pred", "pred_neutral", "pred_swap", "pred_sub", "pred_sub_base")}
        leak = a["pred_sub"] - a["pred_sub_base"]
        for name, raw in ((f"{arm} vs v3_off", a["pred"] - own["v3_off"]),
                          (f"{arm}: own vs no memory", a["pred"] - a["pred_neutral"]),
                          (f"{arm}: own vs another person's memory", a["pred"] - a["pred_swap"])):
            m, lo, hi = boot(raw.values)
            nm, nlo, nhi = boot((raw - leak).values)
            out.append({"comparison": name, "raw": m, "raw_lo": lo, "raw_hi": hi, "raw_verdict": verdict(m, lo, hi),
                        "leak_excess": float(leak.mean()), "net": nm, "net_lo": nlo, "net_hi": nhi,
                        "net_verdict": verdict(nm, nlo, nhi)})
    return pd.DataFrame(out)


def swap_split(pr: pd.DataFrame) -> pd.DataFrame:
    g0 = pr[(pr.label == "v3") & (pr.seed == pr.seed.min())].sort_values(["subject", "trial"])
    order = {int(s): tuple(g.y) for s, g in g0.groupby("subject")}
    donor = g0.groupby("subject").donor.first().astype(int)
    same = pd.Series({int(s): order[int(s)] == order[int(d)] for s, d in donor.items()})
    agree = np.mean([np.mean(np.array(order[int(s)]) == np.array(order[int(d)])) for s, d in donor.items()])
    out = []
    for arm in ("v3", "v3_band"):
        g = pr[pr.label == arm]
        d = person_acc(g, "pred")[arm] - person_acc(g, "pred_swap")[arm]
        for name, idx in (("donor has the same order", same[same].index), ("donor has another order", same[~same].index)):
            if len(idx) > 1:
                m, lo, hi = boot(d.loc[idx].values)
                out.append({"arm": arm, "group": name, "n_people": len(idx), "own_minus_swap": m, "lo": lo, "hi": hi})
    df = pd.DataFrame(out)
    df.attrs["label_agreement"] = float(agree)
    return df


def majority_by_fold() -> dict:
    """For each dev fold: the majority label at each session-1 position among its training people (-1: a tie)."""
    from eegproj.data import PreprocConfig
    from eegproj.folds import ALL_SUBJECTS, dev_folds
    tag = PreprocConfig(l_freq=5.0).tag()
    y1 = {s: np.load(Path("cache") / f"openbmi_s{s:02d}_{tag}.npz")["1/y"] for s in ALL_SUBJECTS}
    out = {}
    for f in dev_folds(ALL_SUBJECTS, n_val=5):
        frac = np.stack([y1[s] for s in f.train]).mean(axis=0)
        out[f.name] = np.where(frac > 0.5, 1, np.where(frac < 0.5, 0, -1))
    return out


def position_lean(allp: pd.DataFrame, maj: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """allp: label, fold, seed, subject, trial, y, pred. Returns (per person and label, summary)."""
    m = np.array([maj[f][t - 1] for f, t in zip(allp.fold.values, allp.trial.values)])
    d = allp.assign(maj=m)
    d = d[d.maj >= 0]
    rows = []
    for (lab, s), g in d.groupby(["label", "subject"]):
        cell = g.groupby(["y", "maj"]).pred.mean()
        if len(cell) == 4:
            rows.append({"label": lab, "subject": int(s),
                         "lean": 100 * float(((cell[(0, 1)] - cell[(0, 0)]) + (cell[(1, 1)] - cell[(1, 0)])) / 2)})
    per = pd.DataFrame(rows)
    t = per.pivot(index="subject", columns="label", values="lean").dropna()
    summ = []
    for lab in t.columns:
        mm, lo, hi = boot(t[lab].values)
        summ.append({"label": lab, "n_people": len(t), "lean_pts": mm, "lo": lo, "hi": hi})
    for a, b in (("v3", "v3_off"), ("v3_band", "v3_off"), ("v3_off", "Brun"), ("Brun", "A")):
        if a in t and b in t:
            mm, lo, hi = boot((t[a] - t[b]).values)
            summ.append({"label": f"{a} minus {b}", "n_people": len(t), "lean_pts": mm, "lo": lo, "hi": hi})
    return per, pd.DataFrame(summ)


def blocks(allp: pd.DataFrame) -> pd.DataFrame:
    d = allp.assign(ok=allp.pred == allp.y, block=((allp.trial - 1) // 20) * 20 + 1)
    t = d.groupby(["label", "block", "subject", "seed"]).ok.mean().groupby(["label", "block", "subject"]).mean()
    return (t.groupby(["label", "block"]).mean() * 100).unstack("label")


def committees(pr: pd.DataFrame, folds=FOLDS, seeds=SEEDS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Committee check.
    A committee's decision value for a trial is the mean of its members' decision values. Returns (per person
    accuracy in % for each committee and reference, comparisons by the rule)."""
    arms = ("v3_off", "v3", "v3_band")
    w = pr.pivot_table(index=["subject", "trial"], columns=["label", "seed"], values="d")
    y = pr[(pr.label == "v3_off") & (pr.seed == seeds[0])].set_index(["subject", "trial"]).y.loc[w.index]
    acc = lambda d: ((d > 0).astype(int) == y).groupby(level=0).mean() * 100
    t = {"C9": acc(w.mean(axis=1)), "C6 v3_off + v3_band": acc(w[["v3_off", "v3_band"]].mean(axis=1)),
         "mixed C3": pd.concat([acc(w.xs(s, axis=1, level="seed").mean(axis=1)) for s in seeds], axis=1).mean(axis=1)}
    for a in arms:
        t[f"C3 {a}"] = acc(w[a].mean(axis=1))
        t[f"one {a}"] = pd.concat([acc(w[a][s]) for s in seeds], axis=1).mean(axis=1)
    ch = pd.concat([pd.read_csv(CHEAP / f"preds_{f}.csv.gz") for f in folds], ignore_index=True)
    b = ch[ch.label == "Brun"].pivot_table(index=["subject", "trial"], columns="seed", values="pred").loc[w.index]
    t["one Brun"] = pd.concat([(b[s] == y).groupby(level=0).mean() * 100 for s in seeds], axis=1).mean(axis=1)
    t["vote of 3 Brun"] = ((b.sum(axis=1) >= 2).astype(int) == y).groupby(level=0).mean() * 100
    t = pd.DataFrame(t)
    comps = []
    for a, bb in (("C9", "one Brun"), ("C9", "vote of 3 Brun"), ("C9", "C3 v3_off"), ("mixed C3", "C3 v3_off"),
                  ("C3 v3_off", "one v3_off"), ("C3 v3", "one v3"), ("C3 v3_band", "one v3_band"),
                  ("C3 v3_off", "vote of 3 Brun"), ("C6 v3_off + v3_band", "C3 v3_off"), ("C3 v3", "C3 v3_off")):
        m, lo, hi = boot((t[a] - t[bb]).values)
        comps.append({"comparison": f"{a} vs {bb}", "acc_a": float(t[a].mean()), "acc_b": float(t[bb].mean()),
                      "diff": m, "lo": lo, "hi": hi, "verdict": verdict(m, lo, hi),
                      "people_higher": int((t[a] > t[bb] + 1e-9).sum()), "people_lower": int((t[a] < t[bb] - 1e-9).sum())})
    return t, pd.DataFrame(comps)


def main(jobs: Path = JOBS, folds=FOLDS, seeds=SEEDS, out: Path = OUT / "extra"):
    out.mkdir(parents=True, exist_ok=True)
    pr = load_preds(jobs, folds, seeds)
    net = net_of_leak(pr)
    net.to_csv(out / "net_of_leak.csv", index=False)
    sp = swap_split(pr)
    sp.to_csv(out / "swap_split.csv", index=False)
    ch = pd.concat([pd.read_csv(CHEAP / f"preds_{f}.csv.gz") for f in folds], ignore_index=True)
    ch = ch[ch.label.isin(["A", "Brun"]) & ch.seed.isin(list(seeds))]
    cols = ["label", "fold", "seed", "subject", "trial", "y", "pred"]
    allp = pd.concat([ch[cols], pr[cols]], ignore_index=True)
    per, lean = position_lean(allp, majority_by_fold())
    per.to_csv(out / "position_lean_per_person.csv", index=False)
    lean.to_csv(out / "position_lean.csv", index=False)
    bl = blocks(allp)
    bl.to_csv(out / "accuracy_by_block.csv")
    ct, cc = committees(pr, folds, seeds)
    ct.to_csv(out / "committees_per_person.csv")
    cc.to_csv(out / "committees.csv", index=False)
    pd.set_option("display.width", 250)
    lines = ["Net of the leak control (points; per person, seed means; 95% bootstrap over people)",
             net.round(2).to_string(index=False), "",
             f"Own vs another person's memory, by the donor's label order on trials 21-200 "
             f"(person and donor labels agree at {100 * sp.attrs['label_agreement']:.1f}% of positions)",
             sp.round(2).to_string(index=False), "",
             "Position lean (exploratory; points; people with all four cells)",
             lean.round(2).to_string(index=False), "",
             "Accuracy by block of 20 trials (first trial of the block; %, mean over people of seed means)",
             bl.round(1).to_string(), "",
             "Committees (exploratory; mean of the members' decision values; accuracy %, points, the rule)",
             cc.round(2).to_string(index=False)]
    txt = "\n".join(lines)
    print(txt)
    (out / "extra.log").write_text(txt + "\n")


if __name__ == "__main__":
    main()
