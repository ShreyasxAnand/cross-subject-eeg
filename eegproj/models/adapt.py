"""Adapt v1: the EEGNet backbone conditioned on the person's resting spectrum.

A small encoder reads the person's rest features (26 channels x 13 log-power bins) and sets a gain for every input
channel and a scale and shift (FiLM) for the temporal and the spatial feature maps. The conditioning layers start
at zero, so at the start the network computes exactly plain EEGNet.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .backbone import EEGNetBackbone, MaxNorm  # noqa: F401  (re-exported: older code imports them from here)


class RestTable:
    """Rest features on the device, one row per subject id (index = subject number).

    Training people get a new random window of their recording every epoch (`resample`); validation and test
    people keep their full recording. Rows of people not given are NaN, so a lookup of an unknown person fails
    loudly in the forward pass.
    """

    def __init__(self, fixed: dict, train_windows: dict | None = None, device="cpu", seed: int = 0):
        """
        Args:
            fixed: (dict) {subject: array C x n_bins} for validation and test people (their full recording)
            train_windows: (dict) {subject: array n_windows x C x n_bins} for training people
            device: (str or torch.device) where the table is kept
            seed: (int) seed of the table's own random generator
        """
        import numpy as np
        train_windows = train_windows or {}
        ids = list(fixed) + list(train_windows)
        shape = next(iter(fixed.values())).shape if fixed else next(iter(train_windows.values())).shape[1:]
        self.table = torch.full((max(ids) + 1, *shape), float("nan"), dtype=torch.float32, device=device)
        for s, f in fixed.items():
            self.table[s] = torch.as_tensor(f, dtype=torch.float32, device=device)
        self.train_ids = sorted(train_windows)
        if self.train_ids:
            self.windows = torch.stack([torch.as_tensor(train_windows[s], dtype=torch.float32)
                                        for s in self.train_ids]).to(device)       # (n_train, n_windows, C, B)
            self._ids = torch.as_tensor(self.train_ids, device=device)
            self.rng = np.random.default_rng([seed, 4242])          # own generator: torch's streams untouched
            self.resample()

    def resample(self):
        """Put one window per training person, drawn at random, into that person's row."""
        if not self.train_ids:
            return
        pick = torch.as_tensor(self.rng.integers(0, self.windows.shape[1], len(self.train_ids)),
                               device=self.windows.device)
        self.table[self._ids] = self.windows[torch.arange(len(self.train_ids), device=self.windows.device), pick]

    def lookup(self, subject: torch.Tensor) -> torch.Tensor:
        """
        Args:
            subject: (Tensor) subject ids, batch_size

        Returns:
            (Tensor) each trial's rest features, batch_size x C x n_bins
        """
        if (subject < 0).any():           # a negative index would silently read another person's row from the end
            raise ValueError("negative subject id (a fake person?) has no row in the rest table")
        return self.table[subject]


class AdaptNet(nn.Module):
    """EEGNet whose input gain and feature maps are set by the person's rest features.

    `takes_batch = True`: the training loop passes the whole batch dict, not only the trials.
    """
    takes_batch = True

    def __init__(self, n_chans: int, n_times: int, sfreq: float, n_outputs: int = 2, conditioning: bool = True,
                 n_bins: int = 13, n_latent: int = 4, hidden: int = 16, enc_drop: float = 0.25):
        """
        Args:
            n_chans: (int) number of electrodes C
            n_times: (int) number of time samples T in a trial
            sfreq: (float) sampling rate in Hz
            n_outputs: (int) number of classes
            conditioning: (bool) False builds the backbone alone (the control arm)
            n_bins: (int) number of log-power bins per channel in the rest features
            n_latent: (int) size of the encoder's output per channel
            hidden: (int) size of the encoder's hidden layer
            enc_drop: (float) dropout probability inside the encoder
        """
        super().__init__()
        self.backbone = EEGNetBackbone(n_chans, n_times, sfreq, n_outputs)          # built first: same init as EEGNet
        self.conditioning = conditioning
        self.rest: RestTable | None = None
        if conditioning:
            F1, FD = self.backbone.F1, self.backbone.F1 * self.backbone.D
            # encoder: one small MLP shared across channels, rest spectrum of a channel -> n_latent numbers
            self.encoder = nn.Sequential(nn.Linear(n_bins, hidden), nn.ELU(), nn.Dropout(enc_drop),
                                         nn.Linear(hidden, n_latent))
            # the three conditioning outputs: input gain, FiLM of the temporal maps, FiLM of the spatial maps
            self.gain = nn.Linear(n_latent, 1)
            self.film_temporal = nn.Linear(n_latent, 2 * F1)
            self.film_spatial = nn.Linear(n_latent, 2 * FD)
            for lin in (self.gain, self.film_temporal, self.film_spatial):         # neutral start: plain EEGNet
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

    def attach_rest(self, table: RestTable | None):
        """Give the network the table it looks rest features up in."""
        self.rest = table

    def start_epoch(self, epoch: int):
        """Called by train.fit before each training epoch: a new random rest window per training person."""
        if self.conditioning and self.rest is not None:
            self.rest.resample()

    def condition(self, feats: torch.Tensor):
        """Turn rest features into the backbone's conditioning inputs.

        Args:
            feats: (Tensor) rest features, batch_size x C x n_bins

        Returns:
            gain: (Tensor) per-channel input gain, batch_size x C
            film_t: (tuple) (scale, shift) for the temporal maps, each batch_size x F1
            film_s: (tuple) (scale, shift) for the spatial maps, each batch_size x (F1 * D)
        """
        z = self.encoder(feats)                                      # (B, C, 4), shared across channels
        gain = 1.0 + self.gain(z).squeeze(-1)
        e = z.mean(dim=1)                                            # person embedding (B, 4)
        st, ht = self.film_temporal(e).chunk(2, dim=-1)
        ss, hs = self.film_spatial(e).chunk(2, dim=-1)
        return gain, (1.0 + st, ht), (1.0 + ss, hs)

    def forward(self, batch: dict) -> torch.Tensor:
        """
        Args:
            batch: (dict) "x": trials, batch_size x C x T; and either "rest": rest features, batch_size x C x n_bins,
                or "subject": subject ids, batch_size (looked up in the attached table)

        Returns:
            (Tensor) class scores (logits), batch_size x n_outputs
        """
        if not self.conditioning:
            return self.backbone(batch["x"])
        feats = batch["rest"] if "rest" in batch else self.rest.lookup(batch["subject"])
        if not torch.isfinite(feats).all():           # an unknown person's row is NaN: fail, do not predict class 0
            raise ValueError("non-finite rest features (a person without a rest row?)")
        gain, film_t, film_s = self.condition(feats)
        return self.backbone(batch["x"], gain, film_t, film_s)


def count_parameters(model: nn.Module) -> dict:
    """Trainable parameters per part (parametrised weights counted once, as stored).

    Args:
        model: (nn.Module) any network; an AdaptNet is also broken down by part

    Returns:
        (dict) {"total": n, and for an AdaptNet "backbone", "encoder", "gain", "film_temporal", "film_spatial"}
    """
    def n(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)
    out = {"total": n(model)}
    if isinstance(model, AdaptNet):
        out["backbone"] = n(model.backbone)
        if model.conditioning:
            out.update({"encoder": n(model.encoder), "gain": n(model.gain),
                        "film_temporal": n(model.film_temporal), "film_spatial": n(model.film_spatial)})
    return out
