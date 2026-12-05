"""Where do the trained networks make their errors?

Uses the stored per-trial predictions of the EEGNet + alignment networks (6 folds x 3 seeds) and of the 9 networks
per fold; nothing is run again. Three things are checked:
- do the networks disagree on the trials they get wrong (then averaging helps), or are the same trials wrong for
  all of them;
- how the errors are spread over people (accuracy bands and each band's share of all errors);
- whether errors pile up after the change of run, drift with time, or come from a one-sided decision bias.

    python -m analysis.error_breakdown       # -> results/analysis/errors_per_person.csv, error_breakdown.log, ...
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.common import FOLD, OUT, boot, fmt

JOBS = "results/jobs/adapt_v3"
OUT.mkdir(parents=True, exist_ok=True)
rows = []
for arm in ("v3_off", "v3", "v3_band"):
    for fold in FOLD:
        for seed in (0, 1, 2):
            p = pd.read_csv(f"{JOBS}/{arm}/{fold}_seed{seed}/preds.csv.gz")
            p["arm"], p["fold"], p["seed"] = arm, fold, seed
            rows.append(p)
P = pd.concat(rows, ignore_index=True)
P["ok"] = (P.pred == P.y).astype(float)
P["net"] = P.arm + "_" + P.seed.astype(str)
lines = []
say = lambda s="": (print(s), lines.append(s))

# ---- per trial: 9 networks ----
T = P.pivot_table(index=["subject", "trial", "y"], columns="net", values="ok").reset_index()
nets = [c for c in T.columns if c not in ("subject", "trial", "y")]
T["n_ok"] = T[nets].sum(1)
D = P.pivot_table(index=["subject", "trial", "y"], columns="net", values="d").reset_index()
T["d_mean"] = D[nets].mean(1).values
T["run"] = np.where(T.trial <= 100, "offline", "online")
say(f"trials {len(T)}, people {T.subject.nunique()}, networks per trial {len(nets)}; trial index range {T.trial.min()}-{T.trial.max()}")
say(f"one network (mean of 9): {T[nets].mean().mean() * 100:.2f}%; committee (mean logit of 9): {((T.d_mean > 0) == (T.y == 1)).mean() * 100:.2f}%")
h = T.n_ok.value_counts(normalize=True).sort_index() * 100
say("share of trials by number of the 9 networks that are right: " + ", ".join(f"{int(k)}: {v:.1f}%" for k, v in h.items()))
allw, allr = (T.n_ok == 0).mean() * 100, (T.n_ok == 9).mean() * 100
say(f"all 9 right {allr:.1f}%, all 9 wrong {allw:.1f}%, split {100 - allr - allw:.1f}%;  at most 1 right of 9: {(T.n_ok <= 1).mean() * 100:.1f}%")
err = 100 - T[nets].mean().mean() * 100
sys_err = (T.n_ok <= 2).mean() * 100
say(f"mean error {err:.1f} points; trials where at least 7 of 9 networks are wrong: {sys_err:.1f}% of trials "
    f"(= {((9 - T.n_ok[T.n_ok <= 2]) / 9).sum() / len(T) * 100:.1f} points of the error, {((9 - T.n_ok[T.n_ok <= 2]) / 9).sum() / len(T) * 100 / err * 100:.0f}% of it)")
# upper bound of a perfect arbiter among the 9 (any network right)
say(f"trials where at least one of 9 is right (oracle arbiter bound): {(T.n_ok >= 1).mean() * 100:.1f}%")

# ---- per person ----
g = T.groupby("subject")
pp = pd.DataFrame({
    "acc_one": g[nets].mean().mean(1) * 100,
    "acc_committee": g.apply(lambda d: ((d.d_mean > 0) == (d.y == 1)).mean() * 100),
    "disagree": g.apply(lambda d: ((d.n_ok > 0) & (d.n_ok < 9)).mean() * 100),
    "all_wrong": g.apply(lambda d: (d.n_ok == 0).mean() * 100),
    "pred_right_share": g.apply(lambda d: (d.d_mean > 0).mean() * 100),
    "acc_offline": g.apply(lambda d: d[d.run == "offline"][nets].mean().mean() * 100),
    "acc_online": g.apply(lambda d: d[d.run == "online"][nets].mean().mean() * 100),
    "recall_left": g.apply(lambda d: d[d.y == 0][nets].mean().mean() * 100),
    "recall_right": g.apply(lambda d: d[d.y == 1][nets].mean().mean() * 100),
})
# label-free median threshold per person on the committee logit, and the label-using best threshold (diagnostic)
def med(d):
    return ((d.d_mean > d.d_mean.median()) == (d.y == 1)).mean() * 100
def best_thr(d):
    v = np.sort(d.d_mean.values)
    return max((((d.d_mean > t) == (d.y == 1)).mean() * 100) for t in v)
pp["committee_median_thr"] = g.apply(med)
pp["committee_best_thr"] = g.apply(best_thr)
# AUC of the committee logit: accuracy-free measure of whether the information is there at all
from sklearn.metrics import roc_auc_score
pp["auc"] = g.apply(lambda d: roc_auc_score(d.y, d.d_mean) * 100)
pp.to_csv(OUT / "errors_per_person.csv")
say()
say(f"per person: one network {pp.acc_one.mean():.2f}; committee {pp.acc_committee.mean():.2f}; committee + median threshold (uses 50/50 balance) "
    f"{pp.committee_median_thr.mean():.2f}; committee + best threshold with labels (diagnostic bound) {pp.committee_best_thr.mean():.2f}")
say(f"online minus offline run (one network): {fmt(pp.acc_online - pp.acc_offline)};  offline {pp.acc_offline.mean():.2f}, online {pp.acc_online.mean():.2f}")
say(f"recall right minus recall left: {fmt(pp.recall_right - pp.recall_left)}; mean |difference| {np.abs(pp.recall_right - pp.recall_left).mean():.1f} points; "
    f"people with |difference| > 20: {(np.abs(pp.recall_right - pp.recall_left) > 20).sum()}")
say(f"correlation over people: disagreement vs accuracy {np.corrcoef(pp.disagree, pp.acc_one)[0, 1]:+.2f}")
for lo, hi in ((0, 60), (60, 75), (75, 90), (90, 101)):
    q = pp[(pp.acc_one >= lo) & (pp.acc_one < hi)]
    say(f"  accuracy {lo}-{hi}: {len(q)} people; one {q.acc_one.mean():.1f}; committee {q.acc_committee.mean():.1f}; trials split {q.disagree.mean():.1f}%; "
        f"all 9 wrong {q.all_wrong.mean():.1f}%; AUC {q.auc.mean():.1f}; share of total error {(100 - q.acc_one).sum() / (100 - pp.acc_one).sum() * 100:.0f}%")

# ---- time in session ----
T["block"] = (T.trial - 1) // 20
blk = T.groupby(["subject", "block"])[nets].mean().mean(1).unstack() * 100
say()
say("accuracy by 20-trial block (trials 21-40, ..., 181-200), mean over people: " + ", ".join(f"{v:.1f}" for v in blk.mean().values))
blk.mean().to_csv(OUT / "errors_by_block.csv")

# ---- confidence ----
P["absd"] = P.d.abs()
P["q"] = P.groupby(["net", "fold"]).absd.transform(lambda v: pd.qcut(v, 5, labels=False))
cal = P.groupby("q").ok.mean() * 100
say("accuracy by confidence quintile of |logit difference| (low to high): " + ", ".join(f"{v:.1f}" for v in cal.values))
hc = P[P.q == 4]
say(f"errors in the most confident fifth: {100 - hc.ok.mean() * 100:.1f}% of those trials; share of all errors that sit in the top two confidence fifths: "
    f"{(1 - P[P.q >= 3].ok).sum() / (1 - P.ok).sum() * 100:.0f}%")
T.to_csv(OUT / "errors_per_trial.csv.gz", index=False)

(OUT / "error_breakdown.log").write_text("\n".join(lines) + "\n")
