"""Dial-conditioned Adapt: Adapt v1's conditioning layers, fed a person's dials instead of rest spectra.

- Global dials (mu peak frequency, mu strength above 1/f, 1/f slope, peak-found flag) go through a small MLP to a
  person embedding, which sets the scale and shift (FiLM) of the temporal and the spatial feature maps.
- Per-electrode log power sets a gain for each input channel.
- The gain and FiLM layers start at zero, so at the start the network is exactly plain EEGNet.
On real people the dials are measured from 60 s of rest; on fake people the true dials are known (oracle arms).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .backbone import EEGNetBackbone


class DialTable:
    """Per-subject dials on the device (row = subject id). `fixed`: {subject: (glob (4,), power (C,))} for people
    whose dials do not change (validation and test people; every fake person). `train_windows`: {subject: (glob
    (n_win, 4), power (n_win, C))}; every epoch `resample()` puts one window per training person, drawn at random,
    into its row. Rows of people not given are NaN, so the forward pass fails loudly on an unknown person."""

    def __init__(self, fixed: dict, train_windows: dict | None = None, device="cpu", seed: int = 0):
        train_windows = train_windows or {}
        ids = list(fixed) + list(train_windows)
        g0, p0 = next(iter(fixed.values())) if fixed else (v[0] for v in next(iter(train_windows.values())))
        n = max(ids) + 1
        self.glob = torch.full((n, len(g0)), float("nan"), device=device)
        self.power = torch.full((n, len(p0)), float("nan"), device=device)
        for s, (g, p) in fixed.items():
            self.glob[s] = torch.as_tensor(g, dtype=torch.float32, device=device)
            self.power[s] = torch.as_tensor(p, dtype=torch.float32, device=device)
        self.train_ids = sorted(train_windows)
        if self.train_ids:
            self.wg = torch.stack([torch.as_tensor(train_windows[s][0], dtype=torch.float32)
                                   for s in self.train_ids]).to(device)            # (n_train, n_win, 4)
            self.wp = torch.stack([torch.as_tensor(train_windows[s][1], dtype=torch.float32)
                                   for s in self.train_ids]).to(device)            # (n_train, n_win, C)
            self._ids = torch.as_tensor(self.train_ids, device=device)
            self.rng = np.random.default_rng([seed, 4244])          # own generator: torch's streams untouched
            self.resample()

    def resample(self):
        """Put one window's dials per training person, drawn at random, into that person's row."""
        if not self.train_ids:
            return
        pick = torch.as_tensor(self.rng.integers(0, self.wg.shape[1], len(self.train_ids)), device=self.wg.device)
        rows = torch.arange(len(self.train_ids), device=self.wg.device)
        self.glob[self._ids] = self.wg[rows, pick]
        self.power[self._ids] = self.wp[rows, pick]

    def lookup(self, subject: torch.Tensor):
        """Subject ids (batch_size) -> (global dials batch_size x 4, per-electrode power batch_size x C)."""
        if (subject < 0).any():           # a negative index would silently read another person's row from the end
            raise ValueError("negative subject id has no row in the dial table")
        return self.glob[subject], self.power[subject]

    def set_rows(self, rows, glob: torch.Tensor, power: torch.Tensor):
        """Overwrite rows (evaluation only); returns the old values for `set_rows` to restore."""
        r = torch.as_tensor(rows, device=self.glob.device)
        old = (self.glob[r].clone(), self.power[r].clone())
        self.glob[r], self.power[r] = glob, power
        return old


class DialAdaptNet(nn.Module):
    """EEGNet conditioned on a person's dials (measured from rest on real people, known exactly on fake people).

    `takes_batch = True`: the training loop passes the whole batch dict, not only the trials.
    """
    takes_batch = True

    def __init__(self, n_chans: int, n_times: int, sfreq: float, n_outputs: int = 2, n_global: int = 4,
                 n_latent: int = 4, hidden: int = 16, enc_drop: float = 0.25):
        """
        Args:
            n_chans: (int) number of electrodes C
            n_times: (int) number of time samples T in a trial
            sfreq: (float) sampling rate in Hz
            n_outputs: (int) number of classes
            n_global: (int) number of global dials (mu frequency, mu strength, 1/f slope, peak-found flag)
            n_latent: (int) size of the person embedding
            hidden: (int) size of the MLP's hidden layer
            enc_drop: (float) dropout probability inside the MLP
        """
        super().__init__()
        self.backbone = EEGNetBackbone(n_chans, n_times, sfreq, n_outputs)          # built first: same init as EEGNet
        F1, FD = self.backbone.F1, self.backbone.F1 * self.backbone.D
        self.mlp = nn.Sequential(nn.Linear(n_global, hidden), nn.ELU(), nn.Dropout(enc_drop),
                                 nn.Linear(hidden, n_latent))
        self.gain = nn.Linear(1, 1)
        self.film_temporal = nn.Linear(n_latent, 2 * F1)
        self.film_spatial = nn.Linear(n_latent, 2 * FD)
        for lin in (self.gain, self.film_temporal, self.film_spatial):             # neutral start: plain EEGNet
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.dials: DialTable | None = None

    def attach_dials(self, table: DialTable | None):
        """Give the network the table it looks dials up in."""
        self.dials = table

    def start_epoch(self, epoch: int):
        """Called by train.fit before each training epoch: a new random rest window per training person."""
        if self.dials is not None:
            self.dials.resample()

    def condition(self, glob: torch.Tensor, power: torch.Tensor):
        """Turn a person's dials into the backbone's conditioning inputs.

        Args:
            glob: (Tensor) global dials, batch_size x n_global
            power: (Tensor) per-electrode log power, batch_size x C

        Returns:
            gain: (Tensor) per-channel input gain, batch_size x C
            film_t: (tuple) (scale, shift) for the temporal maps, each batch_size x F1
            film_s: (tuple) (scale, shift) for the spatial maps, each batch_size x (F1 * D)
        """
        e = self.mlp(glob)
        gain = 1.0 + self.gain(power.unsqueeze(-1)).squeeze(-1)
        st, ht = self.film_temporal(e).chunk(2, dim=-1)
        ss, hs = self.film_spatial(e).chunk(2, dim=-1)
        return gain, (1.0 + st, ht), (1.0 + ss, hs)

    def forward(self, batch: dict) -> torch.Tensor:
        """
        Args:
            batch: (dict) "x": trials, batch_size x C x T; and either "glob" and "power" (the dials), or "subject":
                subject ids, batch_size (looked up in the attached table)

        Returns:
            (Tensor) class scores (logits), batch_size x n_outputs
        """
        if "glob" in batch:
            glob, power = batch["glob"], batch["power"]
        else:
            glob, power = self.dials.lookup(batch["subject"])
        if not (torch.isfinite(glob).all() and torch.isfinite(power).all()):
            raise ValueError("non-finite dials (a person without a dial row?)")
        gain, film_t, film_s = self.condition(glob, power)
        return self.backbone(batch["x"], gain, film_t, film_s)


def count_parameters_dial(model: DialAdaptNet) -> dict:
    """Trainable parameters per part: {"total", "backbone", "mlp", "gain", "film_temporal", "film_spatial"}."""
    def n(*ms):
        return sum(p.numel() for m in ms for p in m.parameters() if p.requires_grad)
    return {"total": n(model), "backbone": n(model.backbone), "mlp": n(model.mlp), "gain": n(model.gain),
            "film_temporal": n(model.film_temporal), "film_spatial": n(model.film_spatial)}
