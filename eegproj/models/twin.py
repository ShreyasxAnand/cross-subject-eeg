"""Mirror-twin EEGNet: an EEGNet built so that swapping left and right electrodes flips its decision.

Left against right hand imagery should flip when left and right electrodes are swapped. Every learned spatial
filter is applied as it is ("direct") and with its channel axis swapped ("mirror"); the two streams go through the
same later layers and one score vector, and the decision value is

    d(x) = score(direct) - score(mirror),        logits = [-d/2, +d/2]

so d(Px) = -d(x) for every input (P = the swap) and no bias term can exist. 2,184 learned parameters (EEGNet:
2,362), at about 1.25 times the cost of one EEGNet.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..channels import mirror_index
from .backbone import EEGNetBackbone


class MirrorTwinNet(nn.Module):
    """EEGNet whose decision flips exactly when left and right electrodes are swapped.

    Every spatial filter is applied as it is (direct stream) and with its channel axis mirrored (mirror stream).
    Both streams share all later layers and one score vector; the decision value is their difference.
    """
    takes_batch = False

    def __init__(self, n_chans: int, n_times: int, sfreq: float, n_outputs: int = 2, mirror=None, **backbone_kw):
        """
        Args:
            n_chans: (int) number of electrodes C
            n_times: (int) number of time samples T in a trial
            sfreq: (float) sampling rate in Hz
            n_outputs: (int) number of classes
            mirror: (list of int) for every channel, the index of its left-right partner; None means the
                project's 26-channel set
            backbone_kw: EEGNetBackbone arguments (drop_prob, F1, D, ...; used by the hyperparameter search).
                None given: the baseline's
        """
        super().__init__()
        if n_outputs != 2:
            raise ValueError("the decision value is defined for two classes")
        mirror = mirror_index() if mirror is None else [int(i) for i in mirror]
        if len(mirror) != n_chans or sorted(mirror) != list(range(n_chans)) or any(mirror[mirror[i]] != i
                                                                                    for i in range(n_chans)):
            raise ValueError("mirror must be a swap of pairs over the network's channels")
        self.backbone = EEGNetBackbone(n_chans, n_times, sfreq, n_outputs, **backbone_kw)   # first: EEGNet's init
        w = self.backbone.conv_classifier.weight.detach()                           # (2, F2, 1, T')
        self.score = nn.Parameter((w[1] - w[0]) / 2)                                # (F2, 1, T')
        del self.backbone.conv_classifier                                           # no second row, no bias
        self.register_buffer("mirror", torch.as_tensor(mirror, dtype=torch.long))

    # parts
    def _tail(self, u: torch.Tensor) -> torch.Tensor:
        """The layers after the spatial convolution, shared by both streams.

        Args:
            u: (Tensor) spatial maps, N x (F1 * D) x 1 x T

        Returns:
            (Tensor) one score per row, N
        """
        bb = self.backbone
        # rest of block 1
        h = bb.bnorm_1(u)
        h = F.elu(h)
        h = bb.pool_1(h)
        h = bb.drop_1(h)

        # block 2
        h = bb.conv_separable_depth(h)
        h = bb.conv_separable_point(h)
        h = bb.bnorm_2(h)
        h = F.elu(h)
        h = bb.pool_2(h)
        h = bb.drop_2(h)                             # N x F2 x 1 x n_out_time

        # one learned score vector instead of a two-row classifier
        return (h * self.score).sum(dim=(1, 2, 3))

    def scores(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Score both streams in one pass.

        Args:
            x: (Tensor) trials, batch_size x C x T

        Returns:
            s_direct: (Tensor) score of the direct stream, batch_size
            s_mirror: (Tensor) score of the mirror stream, batch_size
        """
        bb = self.backbone
        # temporal layer, once for both streams (it treats every channel alike)
        h = x.unsqueeze(1)                           # batch_size x 1 x C x T
        h = bb.conv_temporal(h)
        h = bb.bnorm_temporal(h)                     # batch_size x F1 x C x T

        # spatial filters as they are, and the same filters with left and right channels swapped
        w = bb.conv_spatial.weight                   # (F1 * D) x 1 x C x 1, max-norm applied
        w_mirror = w.index_select(2, self.mirror)
        u_direct = F.conv2d(h, w, groups=bb.F1)
        u_mirror = F.conv2d(h, w_mirror, groups=bb.F1)
        u = torch.cat([u_direct, u_mirror])          # the two streams stacked on the batch axis

        s = self._tail(u)
        return s[: x.shape[0]], s[x.shape[0]:]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (Tensor) trials, batch_size x C x T

        Returns:
            (Tensor) class scores (logits) [-d / 2, +d / 2], batch_size x 2, with d = direct score - mirror score
        """
        s_direct, s_mirror = self.scores(x)
        d = s_direct - s_mirror
        return torch.stack([-d / 2, d / 2], dim=1)

    def two_pass(self, x: torch.Tensor) -> torch.Tensor:
        """The same decision computed the long way, for tests (evaluation mode): the body on x and on the mirrored
        trial x[:, mirror], each through the unmirrored filters."""
        bb = self.backbone

        def body(z):
            h = z.unsqueeze(1)
            h = bb.conv_temporal(h)
            h = bb.bnorm_temporal(h)
            h = bb.conv_spatial(h)
            return self._tail(h)

        d = body(x) - body(x.index_select(1, self.mirror))
        return torch.stack([-d / 2, d / 2], dim=1)


def count_parameters_twin(model: MirrorTwinNet) -> dict:
    """Trainable parameters: {"total", "backbone", "score"}."""
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": n, "backbone": n - model.score.numel(), "score": model.score.numel()}
