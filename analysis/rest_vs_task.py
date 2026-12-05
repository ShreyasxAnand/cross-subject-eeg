"""How much of the difference between people does each unlabelled reference remove?

Per person (54), session 2. C is the mean covariance of the scored trials (21-200). The spread between people is
the mean pairwise affine-invariant Riemannian distance between their C. Each transform below is applied per person
(C -> A C A^T) and the spread is measured again:

  none            A = I
  trace           A = scalar (one gain for the whole head)
  diag_rest       A = diag(rest covariance)^-1/2            a gain per channel, from the rest recording
  diag_first20    A = diag(first-20 covariance)^-1/2        a gain per channel, from the first 20 task trials
  diag_oracle     A = diag(C)^-1/2                          the best any gain per channel could do (uses C itself)
  full_rest       A = (rest covariance)^-1/2                whitening with the rest recording
  full_first20    A = (first-20 covariance)^-1/2            whitening with the first 20 task trials
The `band` rows repeat this with one diagonal per frequency band (5 bands).

    python -m analysis.rest_vs_task          # -> results/analysis/rest_vs_task.log
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt

from analysis.common import OUT, PRE, subject


def dist(A, B):
    w = eigh(B, A, eigvals_only=True)
    return float(np.sqrt(np.sum(np.log(w) ** 2)))


def inv_sqrt(C):
    w, V = np.linalg.eigh(C)
    return (V * w ** -0.5) @ V.T


def tcov(X):
    X = X.astype(np.float64)
    return np.einsum("nct,ndt->cd", X, X) / (X.shape[0] * X.shape[2])


def spread(Cs):
    n = len(Cs)
    return float(np.mean([dist(Cs[i], Cs[j]) for i in range(n) for j in range(i + 1, n)]))


def transforms(C, Cref20, Crest):
    d = lambda M: np.diag(np.diag(M) ** -0.5)
    return {"none": np.eye(len(C)), "trace": np.eye(len(C)) * (np.trace(C) / len(C)) ** -0.5,
            "diag_rest": d(Crest), "diag_first20": d(Cref20), "diag_oracle": d(C),
            "full_rest": inv_sqrt(Crest), "full_first20": inv_sqrt(Cref20)}


def main():
    BANDS = [(5, 8), (8, 13), (13, 20), (20, 30), (30, 45)]
    out = {}
    per_band = {b: {} for b in BANDS}
    for s in range(1, 55):
        d = subject(s)["2"]
        X, rest = d["X"], d["rest"]
        C, C20, Cr = tcov(X[20:]), tcov(X[:20]), tcov(rest[None])
        for k, A in transforms(C, C20, Cr).items():
            out.setdefault(k, []).append(A @ C @ A.T)
        for lo, hi in BANDS:                                 # the same question inside each band
            sos = butter(4, (lo, hi), "bandpass", fs=PRE.sfreq, output="sos")
            Xb = sosfiltfilt(sos, X.astype(np.float64), axis=-1)
            rb = sosfiltfilt(sos, rest.astype(np.float64), axis=-1)
            Cb, Cb20, Cbr = tcov(Xb[20:]), tcov(Xb[:20]), tcov(rb[None])
            T = transforms(Cb, Cb20, Cbr)
            # broadband transforms applied to the band covariance (what one spatial matrix per person does),
            # and band-specific diagonals (what a per-channel gain plus a per-band scale could do at best)
            Tb = transforms(C, C20, Cr)
            for k in ("none", "diag_oracle", "full_first20"):
                per_band[(lo, hi)].setdefault(k + " (broadband transform)", []).append(Tb[k] @ Cb @ Tb[k].T)
            per_band[(lo, hi)].setdefault("diag_oracle (this band)", []).append(T["diag_oracle"] @ Cb @ T["diag_oracle"].T)
            per_band[(lo, hi)].setdefault("full_first20 (this band)", []).append(T["full_first20"] @ Cb @ T["full_first20"].T)
    lines = ["Between-person spread of the scored-trial covariance (session 2, trials 21-200), 54 people",
             f"{'transform':16s} {'spread':>7s} {'removed vs trace':>17s}"]
    sp = {k: spread(v) for k, v in out.items()}
    for k, v in sp.items():
        lines.append(f"{k:16s} {v:7.2f} {100 * (1 - v / sp['trace']):16.0f}%")
    lines.append("")
    lines.append("Inside each band (spread of the band-passed scored-trial covariance)")
    for b, dct in per_band.items():
        spb = {k: spread(v) for k, v in dct.items()}
        base = spb["none (broadband transform)"]
        lines.append(f"  {b[0]:2d}-{b[1]:2d} Hz: " + "; ".join(f"{k} {v:.2f} ({100 * (1 - v / base):+.0f}%)" for k, v in spb.items()))
    txt = "\n".join(lines)
    print(txt)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rest_vs_task.log").write_text(txt + "\n")


if __name__ == "__main__":
    main()
