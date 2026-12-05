"""Erase: EEGNet plus a subject classifier behind a gradient reversal layer.

The subject head (one linear layer, one class per training person) reads the features the class head reads. Its
gradient reaches the backbone reversed, with a strength that follows the DANN schedule (Ganin & Lempitsky 2015),
so the backbone is pushed to drop what identifies the person.
  lambda_max = 1.0  arm P (erase)
  lambda_max = 0.0  arm R (control): the subject head trains, but its gradient does not reach the backbone
In evaluation the network is plain EEGNet's forward.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import EEGNetBackbone


class _GradReverse(torch.autograd.Function):
    """Identity in the forward pass; multiplies the gradient by -lam in the backward pass."""

    @staticmethod
    def forward(ctx, x, lam: float):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def dann_lambda(p: float, lambda_max: float, gamma: float = 10.0) -> float:
    """Reversal strength of the DANN schedule (Ganin & Lempitsky 2015).

    Args:
        p: (float) training progress from 0 to 1
        lambda_max: (float) the strength reached at the end
        gamma: (float) how fast the strength rises

    Returns:
        (float) lambda_max * (2 / (1 + exp(-gamma * p)) - 1)
    """
    return lambda_max * (2.0 / (1.0 + math.exp(-gamma * p)) - 1.0)


class EraseNet(nn.Module):
    """EEGNet with a subject classifier behind a gradient reversal layer, to remove person information.

    `takes_batch = True`: the training loop passes the whole batch dict, not only the trials.
    """
    takes_batch = True

    def __init__(self, n_chans: int, n_times: int, sfreq: float, n_outputs: int = 2, n_subjects: int = 40,
                 lambda_max: float = 1.0, total_epochs: int = 100, batches_per_epoch: int = 1):
        """
        Args:
            n_chans: (int) number of electrodes C
            n_times: (int) number of time samples T in a trial
            sfreq: (float) sampling rate in Hz
            n_outputs: (int) number of classes
            n_subjects: (int) number of training people (classes of the subject head)
            lambda_max: (float) final strength of the gradient reversal; 0 trains the subject head without
                letting its gradient reach the backbone (the control arm)
            total_epochs: (int) planned number of epochs, for the reversal schedule
            batches_per_epoch: (int) training batches per epoch, for the reversal schedule
        """
        super().__init__()
        self.backbone = EEGNetBackbone(n_chans, n_times, sfreq, n_outputs)          # built first: same init as EEGNet
        self.backbone.eval()
        with torch.no_grad():
            feat_dim = self.backbone._features(torch.zeros(1, n_chans, n_times)).flatten(1).shape[1]
        self.backbone.train()
        self.subject_head = nn.Linear(feat_dim, n_subjects)
        self.lambda_max, self.total_epochs, self.batches_per_epoch = float(lambda_max), total_epochs, batches_per_epoch
        self.register_buffer("subject_index", torch.full((1,), -1, dtype=torch.long), persistent=False)
        self.epoch, self.batch = 0, 0
        self._aux = None
        self.subject_log: list[dict] = []           # per epoch: mean lambda, subject-head accuracy on training batches
        self._acc = [0, 0, 0.0]

    def set_training_subjects(self, subject_ids):
        """Map the training people's subject ids to the classes 0..n_subjects-1 of the subject head."""
        idx = torch.full((max(subject_ids) + 1,), -1, dtype=torch.long)
        idx[torch.as_tensor(sorted(subject_ids))] = torch.arange(len(subject_ids))
        self.subject_index = idx.to(self.subject_head.weight.device)

    def start_epoch(self, epoch: int):
        """Called by train.fit before each training epoch: store the last epoch's log and reset the counters."""
        if self.batch:                               # close the previous epoch's log
            self.subject_log.append({"epoch": self.epoch, "lambda": self._acc[2] / self.batch,
                                     "subject_acc": self._acc[0] / max(self._acc[1], 1)})
        self.epoch, self.batch, self._acc = epoch, 0, [0, 0, 0.0]

    def current_lambda(self) -> float:
        """Reversal strength at the current batch."""
        p = min(1.0, (self.epoch + self.batch / self.batches_per_epoch) / self.total_epochs)
        return dann_lambda(p, self.lambda_max)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Trials (batch_size x C x T) -> the features both heads read (batch_size x F2 x 1 x n_out_time)."""
        return self.backbone._features(x)

    def forward(self, batch: dict) -> torch.Tensor:
        """In training mode also computes the subject head's loss, returned by `aux_loss`.

        Args:
            batch: (dict) "x": trials, batch_size x C x T; "subject": subject ids, batch_size (training mode only)

        Returns:
            (Tensor) class scores (logits), batch_size x n_outputs
        """
        # class head: plain EEGNet
        f = self.backbone._features(batch["x"])
        logits = self.backbone.conv_classifier(f)
        logits = logits.flatten(1)

        # subject head, behind the gradient reversal (training only)
        if self.training:
            lam = self.current_lambda()
            z = f.flatten(1)
            z = _GradReverse.apply(z, lam) if self.lambda_max > 0 else z.detach()
            target = self.subject_index.to(z.device)[batch["subject"]]
            if (target < 0).any():
                raise ValueError("a training batch holds a person who is not a training person")
            out = self.subject_head(z)
            self._aux = F.cross_entropy(out, target)
            with torch.no_grad():
                self._acc[0] += int((out.argmax(1) == target).sum()); self._acc[1] += len(target); self._acc[2] += lam
            self.batch += 1
        return logits

    def aux_loss(self, batch: dict) -> torch.Tensor:
        """The subject head's cross-entropy from the last training forward pass (added to the loss by train.fit)."""
        return self._aux
