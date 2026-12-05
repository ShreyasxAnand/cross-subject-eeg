"""Adapt v3: the EEGNet backbone on a whitened input, with a reader of the recording's own unlabelled trials.

Memory. Every trial has a row in a `MemoryBank`. A trial's memory is a set of other trials of its recording: a
random subset in training, all strictly earlier trials in evaluation, so nothing later is ever used.

Reader. For every memory trial the network reads two things it computed itself: the log power of each spatial map
and the decision value. One shared layer embeds them; the embeddings are averaged over the memory (an unordered
set) and centred on the training people's average, so the average recording gives exactly zero.

Levers. From the centred embedding: a bounded scale and a shift for each spatial map after its batch norm, and a
shift of the two logits. The lever layers start at zero, so at the start the network is exactly the backbone.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import EEGNetBackbone

CLIP = 5.0
K_MIN = 20                # smallest training memory (the smallest test memory is the 20 trials before trial 21)


class MemoryBank:
    """X (N, C, T): prepared trials of every recording, one recording after another, each `rec_len` trials in
    recording order. `train_recs`: recordings of training people (they set the centring buffers; only rows of the
    batch's own recording are ever sampled). Tables filled by `refresh`: logp (N, FD), d0 (N,), pooled (N, FD, H):
    for each row, the mean embedding of the rows before it in its recording (row 0 of a recording: `e_bar`)."""

    def __init__(self, X: torch.Tensor, rec_len: int, train_recs=(), seed: int = 0, chunk: int = 500):
        if X.shape[0] % rec_len:
            raise ValueError(f"{X.shape[0]} trials is not a whole number of recordings of {rec_len}")
        self.X, self.rec_len, self.chunk = X, int(rec_len), int(chunk)
        self.n_rec = X.shape[0] // self.rec_len
        self.train_recs = torch.as_tensor(sorted(int(r) for r in train_recs), dtype=torch.long, device=X.device)
        self.gen = torch.Generator(device=X.device)           # own generator: torch's global streams untouched
        self.gen.manual_seed(1_000_003 * int(seed) + 4246)
        self.logp = self.d0 = self.pooled = None

    def rows_of(self, recs: torch.Tensor) -> torch.Tensor:
        L = self.rec_len
        return (recs[:, None] * L + torch.arange(L, device=self.X.device)[None, :]).reshape(-1)

    def sample(self, rows: torch.Tensor) -> torch.Tensor:
        """Training memories. rows (B,) -> (B, K): K different rows of each row's own recording, never the row
        itself; one K per call, uniform in [min(K_MIN, rec_len - 1), rec_len - 1]."""
        L, dev = self.rec_len, self.X.device
        if rows.min() < 0 or rows.max() >= self.X.shape[0]:
            raise ValueError("row outside the memory bank")
        K = int(torch.randint(min(K_MIN, L - 1), L, (1,), generator=self.gen, device=dev))
        rec, pos = rows // L, rows % L
        score = torch.rand(len(rows), L, generator=self.gen, device=dev)
        score.scatter_(1, pos[:, None], 2.0)                  # the trial itself is never in its memory
        return rec[:, None] * L + score.topk(K, dim=1, largest=False).indices

    def tokens(self, model: "AdaptNetV3", rows: torch.Tensor) -> torch.Tensor:
        """rows (...) -> (..., FD, 2): (centred log power of each map, scaled decision value), clipped."""
        p = (self.logp[rows] - model.p_centre).clamp(-CLIP, CLIP)
        d = (self.d0[rows] / model.d_scale).clamp(-CLIP, CLIP)
        return torch.stack([p, d.unsqueeze(-1).expand_as(p)], dim=-1)

    @torch.no_grad()
    def refresh(self, model: "AdaptNetV3", update_centre: bool):
        """Recompute what the network reads from every row with its current weights. update_centre: also set the
        model's centring buffers (p_centre, d_scale, e_bar) from the training recordings; otherwise they are
        used as stored (a loaded checkpoint)."""
        was_training = model.training
        model.eval()
        logp, d0 = [], []
        for a in range(0, self.X.shape[0], self.chunk):
            p, d = model.describe(self.X[a:a + self.chunk])
            logp.append(p)
            d0.append(d)
        self.logp, self.d0 = torch.cat(logp), torch.cat(d0)
        L, dev = self.rec_len, self.X.device
        if update_centre:
            if len(self.train_recs) == 0:
                raise ValueError("no training recordings in the bank to centre on")
            tr = self.rows_of(self.train_recs)
            model.p_centre.copy_(self.logp[tr].mean(dim=0))
            model.d_scale.copy_(self.d0[tr].std().clamp_min(1e-6))
        emb = model.embed(self.tokens(model, torch.arange(self.X.shape[0], device=dev)))      # (N, FD, H)
        emb = emb.view(self.n_rec, L, *emb.shape[1:])
        if update_centre:
            model.e_bar.copy_(emb[self.train_recs].mean(dim=(0, 1)))
        before = torch.cat([torch.zeros_like(emb[:, :1]), emb.cumsum(dim=1)[:, :-1]], dim=1)   # sum of earlier rows
        count = torch.arange(L, device=dev).clamp_min(1).view(1, L, 1, 1)
        pooled = before / count
        pooled[:, 0] = model.e_bar                            # no earlier trial: the average recording (neutral)
        self.pooled = pooled.reshape(self.X.shape[0], *emb.shape[2:])
        model.train(was_training)


class AdaptNetV3(nn.Module):
    """EEGNet on a whitened input, with a reader of the recording's own earlier, unlabelled trials.

    The reader sets a scale and shift for every spatial map and a shift of the two logits. `takes_batch = True`:
    the training loop passes the whole batch dict, not only the trials.
    """
    takes_batch = True

    def __init__(self, n_chans: int, n_times: int, sfreq: float, n_outputs: int = 2, conditioning: bool = True,
                 hidden: int = 16, s_max: float = 1.5, **backbone_kw):
        """
        Args:
            n_chans: (int) number of electrodes C
            n_times: (int) number of time samples T in a trial
            sfreq: (float) sampling rate in Hz
            n_outputs: (int) number of classes
            conditioning: (bool) False builds the backbone alone (the control arm `v3_off`)
            hidden: (int) size of the reader's embedding H
            s_max: (float) bound on the log scale of a spatial map
            backbone_kw: EEGNetBackbone arguments (drop_prob, F1, D, ...; used by the hyperparameter search).
                None given: the baseline's
        """
        super().__init__()
        if n_outputs != 2:
            raise ValueError("the decision value is defined for two classes")
        self.backbone = EEGNetBackbone(n_chans, n_times, sfreq, n_outputs, **backbone_kw)   # first: EEGNet's init
        self.conditioning, self.s_max = bool(conditioning), float(s_max)
        self.bank: MemoryBank | None = None
        self.neutral = False              # evaluation switch: conditioning off (the "no memory" control)
        self._stale = True                # the bank's tables do not match the current weights
        if self.conditioning:
            FD = self.backbone.F1 * self.backbone.D
            self.phi = nn.Linear(2, hidden)
            self.head_film = nn.Linear(hidden, 2, bias=False)
            self.head_logit = nn.Linear(hidden, n_outputs, bias=False)
            nn.init.zeros_(self.head_film.weight)                                   # neutral start: the backbone
            nn.init.zeros_(self.head_logit.weight)
            self.register_buffer("p_centre", torch.zeros(FD))
            self.register_buffer("d_scale", torch.ones(()))
            self.register_buffer("e_bar", torch.zeros(FD, hidden))

    # backbone, in two parts
    def _spatial_maps(self, x: torch.Tensor) -> torch.Tensor:
        """The backbone up to the spatial convolution, before its batch norm.

        Args:
            x: (Tensor) trials, batch_size x C x T

        Returns:
            (Tensor) spatial maps, batch_size x (F1 * D) x 1 x T
        """
        bb = self.backbone
        h = x.unsqueeze(1)                           # batch_size x 1 x C x T
        h = bb.conv_temporal(h)
        h = bb.bnorm_temporal(h)                     # batch_size x F1 x C x T
        h = bb.conv_spatial(h)
        return h

    def _tail(self, z: torch.Tensor) -> torch.Tensor:
        """The backbone after the spatial batch norm.

        Args:
            z: (Tensor) normalised spatial maps, batch_size x (F1 * D) x 1 x T

        Returns:
            (Tensor) class scores (logits), batch_size x n_outputs
        """
        bb = self.backbone
        # rest of block 1
        h = F.elu(z)
        h = bb.pool_1(h)
        h = bb.drop_1(h)

        # block 2
        h = bb.conv_separable_depth(h)
        h = bb.conv_separable_point(h)
        h = bb.bnorm_2(h)
        h = F.elu(h)
        h = bb.pool_2(h)
        h = bb.drop_2(h)

        # classifier
        out = bb.conv_classifier(h)
        return out.flatten(1)

    def _run(self, x: torch.Tensor, film=None) -> torch.Tensor:
        """The backbone's forward (same operations in the same order), with an optional scale and shift.

        Args:
            x: (Tensor) trials, batch_size x C x T
            film: (tuple) optional (scale, shift) for the spatial maps after their batch norm, each
                batch_size x (F1 * D)

        Returns:
            (Tensor) class scores (logits), batch_size x n_outputs
        """
        bb = self.backbone
        u = self._spatial_maps(x)
        z = bb.bnorm_1(u)
        if film is not None:
            z = z * film[0][:, :, None, None] + film[1][:, :, None, None]
        return self._tail(z)

    def describe(self, x: torch.Tensor):
        """What is read from a trial (call in evaluation mode).

        Args:
            x: (Tensor) trials, batch_size x C x T

        Returns:
            logp: (Tensor) log power of each spatial map before its batch norm, batch_size x (F1 * D)
            d: (Tensor) decision value (logit 1 - logit 0) with conditioning off, batch_size
        """
        bb = self.backbone
        u = self._spatial_maps(x)
        logp = torch.log(u.pow(2).mean(dim=(2, 3)) + 1e-8)
        z = bb.bnorm_1(u)
        out = self._tail(z)
        return logp, out[:, 1] - out[:, 0]

    # reader and levers
    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens (..., FD, 2) -> (..., FD, H)."""
        return F.elu(self.phi(tokens))

    def levers(self, e: torch.Tensor):
        """e (B, FD, H), a memory's mean embedding (not centred) -> scale (B, FD), shift (B, FD), logit shift
        (B, n_outputs). Exactly (1, 0, 0) when e == e_bar."""
        c = e - self.e_bar
        raw = self.head_film(c)
        scale = torch.exp(self.s_max * torch.tanh(raw[..., 0] / self.s_max))
        return scale, raw[..., 1], self.head_logit(c.mean(dim=1))

    # memory bank
    def attach_bank(self, bank: MemoryBank | None):
        """Give the network the memory bank it reads earlier trials from."""
        self.bank = bank
        self._stale = True

    def start_epoch(self, epoch: int):
        """Called by train.fit before each training epoch. The tables are normally fresh from the evaluation that
        ended the previous epoch (the weights have not changed since); before the first epoch, or if no evaluation
        followed the last training step, they are made here."""
        if self.conditioning and self.bank is not None and (self.bank.pooled is None or self._stale):
            self.bank.refresh(self, update_centre=True)
            self._stale = False

    def refresh_eval(self):
        """After weights are loaded (best epoch restored, or a checkpoint): recompute the tables with the stored
        centring buffers."""
        if self.conditioning:
            self.bank.refresh(self, update_centre=False)
            self._stale = False

    def load_state_dict(self, *args, **kwargs):
        out = super().load_state_dict(*args, **kwargs)
        self._stale = True                # the tables were read with other weights
        return out

    def forward(self, batch: dict) -> torch.Tensor:
        """
        Args:
            batch: (dict) "x": trials, batch_size x C x T; "row": each trial's row in the memory bank, batch_size;
                optionally "mem_row": the row whose memory is read instead (swapped-memory control, evaluation
                only)

        Returns:
            (Tensor) class scores (logits), batch_size x n_outputs
        """
        x = batch["x"]
        if not self.conditioning or self.neutral:
            return self._run(x)
        if self.bank is None:
            raise ValueError("Adapt v3 needs a memory bank (attach_bank) to condition")
        if self.training:
            if self.bank.pooled is None:
                raise ValueError("the memory bank has not been read yet (start_epoch was not called)")
            self._stale = True
            mem = self.bank.sample(batch["row"])                                     # (B, K) rows
            e = self.embed(self.bank.tokens(self, mem)).mean(dim=1)                  # (B, FD, H)
        else:
            if self._stale:                           # first evaluation batch after training: read again
                self.bank.refresh(self, update_centre=len(self.bank.train_recs) > 0)
                self._stale = False
            rows = batch["mem_row"] if "mem_row" in batch else batch["row"]
            if rows.min() < 0 or rows.max() >= self.bank.pooled.shape[0]:
                raise ValueError("row outside the memory bank")
            e = self.bank.pooled[rows]
        scale, shift, logit_shift = self.levers(e)
        return self._run(x, (scale, shift)) + logit_shift


def count_parameters_v3(model: AdaptNetV3) -> dict:
    """Trainable parameters per part: {"total", "backbone", and with conditioning "reader", "film_spatial",
    "logit_shift"}."""
    def n(*ms):
        return sum(p.numel() for m in ms for p in m.parameters() if p.requires_grad)
    out = {"total": n(model), "backbone": n(model.backbone)}
    if model.conditioning:
        out.update({"reader": n(model.phi), "film_spatial": n(model.head_film), "logit_shift": n(model.head_logit)})
    return out
