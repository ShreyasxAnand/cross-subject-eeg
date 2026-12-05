"""How well can each person be decoded with their own labels?

Classical decoders (CSP + LDA, tangent space + logistic regression) trained on each person's own labelled trials,
cross-validated within a session (5-fold x 2 repeats), for all 54 people. Also the same decoders trained on the
person's session 1 and tested on session 2. This gives a per-person reference to hold the cross-person network
against: if the network is close to it for most people, the remaining gap sits in a few people.

    python -m analysis.own_label_decoders    # -> results/analysis/own_label_decoders.csv
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis.common import BANDS, N_REF, OUT, SF, invsqrtm, subject, tangent

FINE = list(range(8))          # the 8 fine bands 5..45 Hz
BROAD = 9                      # 8-30 Hz


def feat(s: int) -> dict:
    """Trial covariances of one person, per session: in each of the 10 bands (n, 10, 26, 26) and broadband."""
    out = {}
    d = subject(s)
    for sess in ("1", "2"):
        X = d[sess]["X"].astype(np.float64)
        covs = []
        for lo, hi in BANDS:
            sos = butter(4, (lo, hi), "bandpass", fs=SF, output="sos")
            Xb = sosfiltfilt(sos, X, axis=-1)
            covs.append(np.einsum("nct,ndt->ncd", Xb, Xb) / Xb.shape[-1])
        out[f"{sess}/y"] = d[sess]["y"]
        out[f"{sess}/cov"] = np.stack(covs, 1).astype(np.float32)
        out[f"{sess}/cov_raw"] = (np.einsum("nct,ndt->ncd", X, X) / X.shape[-1]).astype(np.float32)
    return out


def csp_fit(C, y, k=2):
    C0, C1 = C[y == 0].mean(0), C[y == 1].mean(0)
    w, V = eigh(C0, C0 + C1)
    return V[:, np.r_[np.arange(k), np.arange(-k, 0)]]


def csp_feat(C, W):
    return np.log(np.maximum(np.einsum("ck,ncd,dk->nk", W, C, W), 1e-10))


def fit_predict(kind, Ctr, ytr, Cte):
    """Ctr, Cte: (n, 10, 26, 26) band covariances. Returns predictions for Cte."""
    if kind == "csp":
        W = csp_fit(Ctr[:, BROAD], ytr)
        ftr, fte = csp_feat(Ctr[:, BROAD], W), csp_feat(Cte[:, BROAD], W)
        clf = LDA()
    elif kind == "fbcsp":
        Ws = [csp_fit(Ctr[:, b], ytr) for b in FINE]
        ftr = np.concatenate([csp_feat(Ctr[:, b], W) for b, W in zip(FINE, Ws)], 1)
        fte = np.concatenate([csp_feat(Cte[:, b], W) for b, W in zip(FINE, Ws)], 1)
        clf = LDA(solver="lsqr", shrinkage="auto")
    elif kind == "ts":
        ref = Ctr[:, BROAD].mean(0)
        ftr, fte = tangent(Ctr[:, BROAD], ref), tangent(Cte[:, BROAD], ref)
        clf = LDA(solver="lsqr", shrinkage="auto")
    elif kind == "fbts":
        refs = [Ctr[:, b].mean(0) for b in FINE]
        ftr = np.concatenate([tangent(Ctr[:, b], r) for b, r in zip(FINE, refs)], 1)
        fte = np.concatenate([tangent(Cte[:, b], r) for b, r in zip(FINE, refs)], 1)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=300))
    elif kind == "bandpower":
        ftr = np.log(np.concatenate([np.diagonal(Ctr[:, b], axis1=1, axis2=2) for b in FINE], 1))
        fte = np.log(np.concatenate([np.diagonal(Cte[:, b], axis1=1, axis2=2) for b in FINE], 1))
        clf = LDA(solver="lsqr", shrinkage="auto")
    return clf.fit(ftr, ytr).predict(fte)


KINDS = ["csp", "fbcsp", "ts", "fbts", "bandpower"]


def one(s):
    f = feat(s)
    row = {"subject": s}
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sess, sl in (("1", slice(None)), ("2", slice(N_REF, None))):
            C, y = f[f"{sess}/cov"].astype(np.float64)[sl], f[f"{sess}/y"][sl]
            for kind in KINDS:
                hit = np.zeros(len(y))
                for tr, te in cv.split(C, y):
                    hit[te] += fit_predict(kind, C[tr], y[tr], C[te]) == y[te]
                row[f"own{sess}_{kind}"] = hit.mean() / 2 * 100
                if sess == "2":      # by run: offline = trials 21-100, online = 101-200
                    row[f"own2_{kind}_offline"] = hit[:80].mean() / 2 * 100
                    row[f"own2_{kind}_online"] = hit[80:].mean() / 2 * 100
        # train on session 1 (own labels), test on session 2 trials 21-200; each session whitened by its own
        # unlabelled reference (session 1: all trials; session 2: the first 20 trials, as the networks do)
        C1, y1 = f["1/cov"].astype(np.float64), f["1/y"]
        C2, y2 = f["2/cov"].astype(np.float64), f["2/y"]
        W1 = invsqrtm(f["1/cov_raw"].astype(np.float64).mean(0))
        W2 = invsqrtm(f["2/cov_raw"].astype(np.float64)[:N_REF].mean(0))
        A1, A2 = W1 @ C1 @ W1, (W2 @ C2 @ W2)[N_REF:]
        for kind in KINDS:
            row[f"xsess_{kind}"] = (fit_predict(kind, A1, y1, A2) == y2[N_REF:]).mean() * 100
    return row


if __name__ == "__main__":
    import os
    rows = Parallel(n_jobs=int(os.environ.get("NJ", 2)))(delayed(one)(s) for s in range(1, 55))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "own_label_decoders.csv", index=False)
    print(df.drop(columns="subject").mean().round(2).to_string())
    net = OUT / "errors_per_person.csv"                # written by analysis.error_breakdown
    if net.exists():
        from scipy.stats import spearmanr
        acc = pd.read_csv(net).set_index("subject").acc_one
        best = df.set_index("subject")[[f"own2_{k}" for k in KINDS]].max(axis=1)
        low = acc.index[acc < 75]
        print(f"people the networks score below 75%: {len(low)}; of these, below 75% with their own labels "
              f"(best of the {len(KINDS)} decoders): {(best[low] < 75).sum()}")
        print(f"rank correlation over people, network accuracy against best own-label decoder: "
              f"{spearmanr(acc, best.loc[acc.index])[0]:+.2f}")
