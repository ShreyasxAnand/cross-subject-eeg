"""Save and reload a trained network together with the scaler it was trained with.

Stages 2 and 3 score fake people with the frozen real-data EEGNet, so each fold's
weights and its training-people normalisation statistics are kept in one file.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .folds import ChannelScaler
from .models import build_model


def save_checkpoint(path: str | Path, model: torch.nn.Module, scaler: ChannelScaler, meta: dict) -> None:
    """`meta` must hold "model" (name) and "model_kw" (arguments for build_model)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "scaler_mean": torch.from_numpy(np.asarray(scaler.mean_, dtype=np.float32)),
        "scaler_std": torch.from_numpy(np.asarray(scaler.std_, dtype=np.float32)),
        "meta": meta,
    }, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    """Return (model in eval mode, scaler, meta)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    meta = ck["meta"]
    model = build_model(meta["model"], **meta["model_kw"])
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    scaler = ChannelScaler()
    scaler.mean_ = ck["scaler_mean"].numpy()
    scaler.std_ = ck["scaler_std"].numpy()
    return model, scaler, meta
