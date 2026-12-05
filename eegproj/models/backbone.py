"""EEGNet backbone shared by every network of ours (Adapt v1 to v3, dial-conditioned Adapt, Erase, mirror-twin).

Plain PyTorch, the same network as braindecode's `EEGNet` with the baseline's hyperparameters. Layers are created
in braindecode's order with the same initialisation, so for one torch seed the initial weights equal the
baseline's (tests/test_adapt_v1.py checks the weights and the outputs).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrize import register_parametrization


class MaxNorm(nn.Module):
    """Weight constraint: every row is rescaled to an L2 norm of at most `max_norm`.

    Same formula as braindecode's MaxNormParametrize.
    """

    def __init__(self, max_norm: float = 1.0):
        """
        Args:
            max_norm: (float) largest L2 norm a row may have
        """
        super().__init__()
        self.max_norm = max_norm

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Args:
            X: (Tensor) a weight; a row is one slice along dimension 0

        Returns:
            (Tensor) the weight with every row of norm above `max_norm` scaled down to it, same shape as X
        """
        rows = X.reshape(X.shape[0], -1)
        norm = rows.norm(p=2, dim=1, keepdim=True)
        safe = torch.where(norm > self.max_norm, norm, torch.ones_like(norm))
        scale = torch.where(norm > self.max_norm, self.max_norm / (safe + 1e-7), torch.ones_like(norm))
        return (rows * scale.to(X.dtype)).reshape_as(X)


class EEGNetBackbone(nn.Module):
    """EEGNet (Lawhern et al. 2018) as the baseline builds it, with optional per-person conditioning inputs.

    Three blocks: a temporal convolution (band-pass filters), a spatial convolution across electrodes (one group
    per temporal filter), and a separable convolution, followed by a convolutional classifier. The conditioning
    inputs of `forward` (a per-channel input gain and a scale and shift of the temporal or spatial feature maps)
    are optional; with none of them the network is exactly EEGNet.
    """

    def __init__(self, n_chans: int, n_times: int, sfreq: float, n_outputs: int = 2, F1: int = 8, D: int = 2,
                 F2: int | None = None, kernel_length: int | None = None, pool1_kernel_size: int | None = None,
                 pool2_kernel_size: int = 8, depthwise_kernel_length: int = 16, drop_prob: float = 0.25,
                 conv_spatial_max_norm: float = 1.0, bn_momentum: float = 0.01, bn_eps: float = 1e-3):
        """
        Args:
            n_chans: (int) number of electrodes C
            n_times: (int) number of time samples T in a trial
            sfreq: (float) sampling rate in Hz; sets the default kernel and pooling lengths
            n_outputs: (int) number of classes
            F1: (int) number of temporal filters
            D: (int) spatial filters per temporal filter
            F2: (int) number of separable filters; None means F1 * D
            kernel_length: (int) temporal kernel in samples; None means half a second (sfreq // 2)
            pool1_kernel_size: (int) first average pooling; None means round(sfreq / 32), so the later layers
                see about 32 Hz as in the paper
            pool2_kernel_size: (int) second average pooling
            depthwise_kernel_length: (int) kernel of the separable convolution in samples
            drop_prob: (float) dropout probability after each pooling
            conv_spatial_max_norm: (float) largest L2 norm of a spatial filter
            bn_momentum: (float) batch-norm momentum
            bn_eps: (float) batch-norm epsilon
        """
        super().__init__()
        kernel_length = int(sfreq // 2) if kernel_length is None else kernel_length       # as build_model("eegnet")
        pool1_kernel_size = max(1, round(sfreq / 32)) if pool1_kernel_size is None else pool1_kernel_size
        F2 = F1 * D if F2 is None else F2
        self.F1, self.D, self.F2, self.n_chans = F1, D, F2, n_chans

        # Same layers, shapes and creation order as braindecode's EEGNet (same random numbers at init).
        # block 1: temporal filters, then spatial filters across the electrodes
        self.conv_temporal = nn.Conv2d(1, F1, (1, kernel_length), bias=False, padding=(0, kernel_length // 2))
        self.bnorm_temporal = nn.BatchNorm2d(F1, momentum=bn_momentum, eps=bn_eps)
        self.conv_spatial = nn.Conv2d(F1, F1 * D, (n_chans, 1), bias=False, groups=F1)
        nn.init.xavier_uniform_(self.conv_spatial.weight, gain=1)                            # Conv2dWithConstraint
        register_parametrization(self.conv_spatial, "weight", MaxNorm(conv_spatial_max_norm))
        self.bnorm_1 = nn.BatchNorm2d(F1 * D, momentum=bn_momentum, eps=bn_eps)
        self.pool_1 = nn.AvgPool2d((1, pool1_kernel_size))
        self.drop_1 = nn.Dropout(drop_prob)

        # block 2: separable convolution (depthwise in time, then pointwise)
        self.conv_separable_depth = nn.Conv2d(F1 * D, F1 * D, (1, depthwise_kernel_length), bias=False,
                                              groups=F1 * D, padding=(0, depthwise_kernel_length // 2))
        self.conv_separable_point = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bnorm_2 = nn.BatchNorm2d(F2, momentum=bn_momentum, eps=bn_eps)
        self.pool_2 = nn.AvgPool2d((1, pool2_kernel_size))
        self.drop_2 = nn.Dropout(drop_prob)

        # classifier: one convolution over all remaining time steps; its length is found with a dummy trial
        self.eval()                                  # probe in eval mode: no dropout draws, no batch-norm update
        with torch.no_grad():
            n_out_time = self._features(torch.zeros(1, n_chans, n_times)).shape[-1]
        self.train()
        self.conv_classifier = nn.Conv2d(F2, n_outputs, (1, n_out_time), bias=True)

        for m in self.modules():                                     # braindecode's glorot_weight_zero_bias
            if isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
            if isinstance(getattr(m, "bias", None), torch.Tensor):
                nn.init.constant_(m.bias, 0)

    @staticmethod
    def _film(h: torch.Tensor, film) -> torch.Tensor:
        """Scale and shift every feature map of every trial (FiLM).

        Args:
            h: (Tensor) feature maps, batch_size x n_maps x height x time
            film: (tuple) (scale, shift), each batch_size x n_maps; None leaves h unchanged

        Returns:
            (Tensor) h * scale + shift, same shape as h
        """
        if film is None:
            return h
        scale, shift = film
        return h * scale[:, :, None, None] + shift[:, :, None, None]

    def _features(self, x, gain=None, film_t=None, film_s=None):
        """Everything before the classifier.

        Args:
            x: (Tensor) trials, batch_size x C x T
            gain: (Tensor) optional per-channel input gain, batch_size x C
            film_t: (tuple) optional (scale, shift) for the temporal maps, each batch_size x F1
            film_s: (tuple) optional (scale, shift) for the spatial maps, each batch_size x (F1 * D)

        Returns:
            (Tensor) features, batch_size x F2 x 1 x n_out_time
        """
        if gain is not None:
            x = x * gain[:, :, None]
        h = x.unsqueeze(1)                           # batch_size x 1 x C x T

        # block 1
        h = self.conv_temporal(h)                    # batch_size x F1 x C x T
        h = self.bnorm_temporal(h)
        h = self._film(h, film_t)
        h = self.conv_spatial(h)                     # batch_size x (F1 * D) x 1 x T
        h = self.bnorm_1(h)
        h = self._film(h, film_s)
        h = F.elu(h)
        h = self.pool_1(h)                           # batch_size x (F1 * D) x 1 x (T / pool1)
        h = self.drop_1(h)

        # block 2
        h = self.conv_separable_depth(h)
        h = self.conv_separable_point(h)             # batch_size x F2 x 1 x (T / pool1)
        h = self.bnorm_2(h)
        h = F.elu(h)
        h = self.pool_2(h)                           # batch_size x F2 x 1 x n_out_time
        h = self.drop_2(h)
        return h

    def forward(self, x, gain=None, film_t=None, film_s=None):
        """
        Args:
            x: (Tensor) trials, batch_size x C x T
            gain: (Tensor) optional per-channel input gain, batch_size x C
            film_t: (tuple) optional (scale, shift) for the temporal maps, each batch_size x F1
            film_s: (tuple) optional (scale, shift) for the spatial maps, each batch_size x (F1 * D)

        Returns:
            (Tensor) class scores (logits), batch_size x n_outputs
        """
        h = self._features(x, gain, film_t, film_s)
        out = self.conv_classifier(h)                # batch_size x n_outputs x 1 x 1
        return out.flatten(1)
