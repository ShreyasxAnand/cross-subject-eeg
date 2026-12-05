"""Model factory: every network of the project is built by name with `build_model`."""
from __future__ import annotations

import torch.nn as nn


def build_model(name: str, n_chans: int, n_times: int, sfreq: float, n_outputs: int = 2, **kw) -> nn.Module:
    """Build a network by name.

    Args:
        name: (str) "eegnet", "shallow" (baselines, from braindecode), "adapt", "adapt2", "dial_adapt", "adapt3",
            "twin" or "erase"
        n_chans: (int) number of electrodes
        n_times: (int) number of time samples in a trial
        sfreq: (float) sampling rate in Hz
        n_outputs: (int) number of classes
        kw: further arguments of the network's own class

    Returns:
        (nn.Module) the network, with freshly initialised weights
    """
    from braindecode.models import EEGNet, ShallowFBCSPNet

    if name == "eegnet":
        # Original EEGNet uses a temporal kernel of half a second (64 at 128 Hz).
        kw.setdefault("kernel_length", int(sfreq // 2))
        # The paper pools 128 Hz down to 32 Hz after the first block. Scale the
        # pooling so the later layers see the same time span at our rate
        # (8 at 250 Hz, 4 at 128 Hz).
        kw.setdefault("pool1_kernel_size", max(1, round(sfreq / 32)))
        return EEGNet(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, **kw)
    if name == "shallow":
        return ShallowFBCSPNet(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, **kw)
    if name == "adapt":
        # Stage 4 Adapt network (eegproj/models/adapt.py): our own EEGNet backbone with the baseline's
        # hyperparameters, conditioned on the person's rest spectrum; conditioning=False is the backbone alone.
        # takes_batch = True: it reads batch["subject"] to look up the person's rest features.
        from .adapt import AdaptNet
        return AdaptNet(n_chans=n_chans, n_times=n_times, sfreq=sfreq, n_outputs=n_outputs, **kw)
    if name == "adapt2":
        # Adapt v2 (eegproj/models/adapt2.py): aligned input, centred conditioning on the reference's features,
        # random spatial mixing during training. takes_batch = True (reads batch["subject"] or batch["feats"]).
        from .adapt2 import AdaptNetV2
        return AdaptNetV2(n_chans=n_chans, n_times=n_times, sfreq=sfreq, n_outputs=n_outputs, **kw)
    if name == "dial_adapt":
        # Dial-conditioned Adapt (eegproj/models/dial_adapt.py): v1's conditioning layers fed measured (real people)
        # or true (fake people) dials. takes_batch = True (reads batch["subject"] or batch["glob"] / ["power"]).
        from .dial_adapt import DialAdaptNet
        return DialAdaptNet(n_chans=n_chans, n_times=n_times, sfreq=sfreq, n_outputs=n_outputs, **kw)
    if name == "adapt3":
        # Adapt v3 (eegproj/models/adapt3.py): our EEGNet backbone on a whitened input, with a reader of the
        # recording's own unlabelled trials (scale and shift on the spatial maps, a shift of the logits);
        # conditioning=False is the backbone alone. takes_batch = True (reads batch["row"]).
        from .adapt3 import AdaptNetV3
        return AdaptNetV3(n_chans=n_chans, n_times=n_times, sfreq=sfreq, n_outputs=n_outputs, **kw)
    if name == "twin":
        # Mirror-twin EEGNet (eegproj/models/twin.py): our EEGNet backbone; every spatial filter is used
        # as it is and mirrored left-to-right; the decision is the difference of the two streams' scores.
        from .twin import MirrorTwinNet
        return MirrorTwinNet(n_chans=n_chans, n_times=n_times, sfreq=sfreq, n_outputs=n_outputs, **kw)
    if name == "erase":
        # Erase network (eegproj/models/erase.py): EEGNet + a subject head behind a gradient reversal layer.
        from .erase import EraseNet
        return EraseNet(n_chans=n_chans, n_times=n_times, sfreq=sfreq, n_outputs=n_outputs, **kw)
    raise ValueError(f"Unknown model: {name}")
