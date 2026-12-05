"""Adapt v2: the EEGNet backbone on an aligned input, with centred conditioning and random spatial mixing.

1. Alignment: each person's trials are whitened with their own unlabelled reference (the first 20 trials of the
   session, or the rest recording) in the data path, before this network.
2. Centred conditioning: Adapt v1's encoder on the reference's log band power, with the encoder's output for the
   training-average reference subtracted, so the average person gets exactly plain EEGNet.
3. Random spatial mixing (training only): each epoch every training person's trials and reference are rotated
   together by a random matrix near the identity.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import EEGNetBackbone


def polar_rotation(M: np.ndarray) -> np.ndarray:
    """The rotation nearest to a square matrix M: U V^T from the SVD M = U S V^T."""
    U, _, Vt = np.linalg.svd(M)
    return U @ Vt


class RefTable:
    """Per-subject reference data on the device (row = subject id).

    S (n, n_bins, C, C): cross-spectral matrices of the aligned, scaled reference. Q (n, C, C): current
    rotation in the aligned space (identity except training rows during training); T = D^-1 Q D the same
    operation on scaled data (`scale` = D's diagonal, the ChannelScaler SDs; None = identity). feats (n, C,
    n_bins): standardised log band power of T S T^T. Rows of people not given are NaN (a lookup fails loudly)."""

    def __init__(self, S: dict, mean: np.ndarray, std: np.ndarray, train_ids=(), device="cpu", seed: int = 0,
                 sigma: float = 0.0, scale: np.ndarray | None = None):
        ids = list(S)
        n_bins, C, _ = next(iter(S.values())).shape
        n = max(ids) + 1
        self.device, self.sigma = device, float(sigma)
        self.S = torch.full((n, n_bins, C, C), float("nan"), dtype=torch.float32, device=device)
        for s, v in S.items():
            self.S[s] = torch.as_tensor(v, dtype=torch.float32, device=device)
        self.Q = torch.eye(C, device=device).repeat(n, 1, 1)
        d = torch.ones(C) if scale is None else torch.as_tensor(np.asarray(scale).ravel(), dtype=torch.float32)
        self.d = d.to(device)
        self.T = self.Q.clone()
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        self.std = torch.as_tensor(std, dtype=torch.float32, device=device)
        self.feats = torch.full((n, C, n_bins), float("nan"), dtype=torch.float32, device=device)
        self._known = torch.as_tensor(sorted(ids), device=device)
        self.train_ids = sorted(train_ids)
        self._tid = torch.as_tensor(self.train_ids, dtype=torch.long, device=device)
        self.rng = np.random.default_rng([seed, 4243])          # own generator: torch's streams untouched
        self._refresh(self._known)

    def _refresh(self, rows: torch.Tensor):
        if len(rows) == 0:
            return
        self.T[rows] = self.Q[rows] * self.d[None, None, :] / self.d[None, :, None]    # D^-1 Q D
        T, S = self.T[rows], self.S[rows]                                       # (r, C, C), (r, B, C, C)
        p = torch.einsum("rci,rbij,rcj->rcb", T, S, T)
        self.feats[rows] = (torch.log10(p) - self.mean) / self.std

    def resample(self):
        """New random rotation for every training person (sigma > 0), features updated to match."""
        if self.sigma <= 0 or not self.train_ids:
            return
        C = self.Q.shape[-1]
        Qs = np.stack([polar_rotation(np.eye(C) + self.sigma * self.rng.standard_normal((C, C)))
                       for _ in self.train_ids])
        self.Q[self._tid] = torch.as_tensor(Qs, dtype=torch.float32, device=self.device)
        self._refresh(self._tid)

    def reset_rotations(self):
        C = self.Q.shape[-1]
        self.Q[:] = torch.eye(C, device=self.device)
        self._refresh(self._known)

    def replace(self, rows: list[int], donors: list[int]):
        """Rows take the donors' reference (S and features); returns the old S to restore with `restore`."""
        r = torch.as_tensor(rows, device=self.device)
        old = self.S[r].clone()
        self.S[r] = self.S[torch.as_tensor(donors, device=self.device)]
        self._refresh(r)
        return old

    def restore(self, rows: list[int], old: torch.Tensor):
        r = torch.as_tensor(rows, device=self.device)
        self.S[r] = old
        self._refresh(r)


class AdaptNetV2(nn.Module):
    """EEGNet on an aligned input, conditioned on the person's reference with exactly centred conditioning.

    `takes_batch = True`: the training loop passes the whole batch dict, not only the trials.
    """
    takes_batch = True

    def __init__(self, n_chans: int, n_times: int, sfreq: float, n_outputs: int = 2, n_bins: int = 13,
                 n_latent: int = 4, hidden: int = 16, enc_drop: float = 0.25):
        """
        Args:
            n_chans: (int) number of electrodes C
            n_times: (int) number of time samples T in a trial
            sfreq: (float) sampling rate in Hz
            n_outputs: (int) number of classes
            n_bins: (int) number of log-power bins per channel in the reference features
            n_latent: (int) size of the encoder's output per channel
            hidden: (int) size of the encoder's hidden layer
            enc_drop: (float) dropout probability inside the encoder
        """
        super().__init__()
        self.backbone = EEGNetBackbone(n_chans, n_times, sfreq, n_outputs)        # built first: same init as EEGNet
        F1, FD = self.backbone.F1, self.backbone.F1 * self.backbone.D
        self.enc_in = nn.Linear(n_bins, hidden)
        self.enc_drop = nn.Dropout(enc_drop)
        self.enc_out = nn.Linear(hidden, n_latent, bias=False)
        self.gain = nn.Linear(n_latent, 1, bias=False)
        self.film_temporal = nn.Linear(n_latent, 2 * F1, bias=False)
        self.film_spatial = nn.Linear(n_latent, 2 * FD, bias=False)
        for lin in (self.gain, self.film_temporal, self.film_spatial):            # neutral start
            nn.init.zeros_(lin.weight)
        self.ref: RefTable | None = None

    def attach_ref(self, table: RefTable | None):
        """Give the network the table it looks reference features up in."""
        self.ref = table

    def start_epoch(self, epoch: int):
        """Called by train.fit before each training epoch: a new random mixing per training person."""
        if self.ref is not None:
            self.ref.resample()

    def condition(self, feats: torch.Tensor):
        """Turn reference features into the backbone's conditioning inputs. Exactly neutral when feats == 0 (the
        training-average reference), whatever the dropout mask.

        Args:
            feats: (Tensor) standardised reference features, batch_size x C x n_bins

        Returns:
            gain: (Tensor) per-channel input gain, batch_size x C
            film_t: (tuple) (scale, shift) for the temporal maps, each batch_size x F1
            film_s: (tuple) (scale, shift) for the spatial maps, each batch_size x (F1 * D)
        """
        d = F.elu(self.enc_in(feats)) - F.elu(self.enc_in.bias)
        z = self.enc_out(self.enc_drop(d))                                       # (B, C, 4)
        gain = 1.0 + self.gain(z).squeeze(-1)
        e = z.mean(dim=1)
        st, ht = self.film_temporal(e).chunk(2, dim=-1)
        ss, hs = self.film_spatial(e).chunk(2, dim=-1)
        return gain, (1.0 + st, ht), (1.0 + ss, hs)

    def forward(self, batch: dict) -> torch.Tensor:
        """
        Args:
            batch: (dict) "x": aligned trials, batch_size x C x T; and either "feats": reference features,
                batch_size x C x n_bins, or "subject": subject ids, batch_size (looked up in the attached table)

        Returns:
            (Tensor) class scores (logits), batch_size x n_outputs
        """
        x = batch["x"]
        if "feats" in batch:
            feats = batch["feats"]
        else:
            s = batch["subject"]
            if (s < 0).any():             # a negative index would silently read another person's row from the end
                raise ValueError("negative subject id (a fake person?) has no row in the reference table")
            feats = self.ref.feats[s]
            if self.training and self.ref.sigma > 0:
                x = torch.bmm(self.ref.T[s], x)                                 # the mixing, re-aligned (D^-1 Q D)
        if not torch.isfinite(feats).all():
            raise ValueError("non-finite reference features (a person without a reference row?)")
        gain, film_t, film_s = self.condition(feats)
        return self.backbone(x, gain, film_t, film_s)


def count_parameters_v2(model: AdaptNetV2) -> dict:
    """Trainable parameters per part: {"total", "backbone", "encoder", "gain", "film_temporal", "film_spatial"}."""
    def n(*ms):
        return sum(p.numel() for m in ms for p in m.parameters() if p.requires_grad)
    return {"total": n(model), "backbone": n(model.backbone), "encoder": n(model.enc_in, model.enc_out),
            "gain": n(model.gain), "film_temporal": n(model.film_temporal), "film_spatial": n(model.film_spatial)}
