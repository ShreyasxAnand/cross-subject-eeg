"""Score fake people with frozen networks trained on real people (Stages 2 and 3)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_checkpoint
from .train import forward


def load_frozen(run_dir: str | Path, device) -> list[tuple]:
    """Every fold checkpoint of a baseline run as (name, model, scaler, meta)."""
    paths = sorted(Path(run_dir).glob("ckpt/*.pt"))
    if not paths:
        raise FileNotFoundError(f"No checkpoints under {run_dir}/ckpt — rerun the baseline to create them")
    return [(p.stem, *load_checkpoint(p, device)) for p in paths]


@torch.no_grad()
def predict_array(model, X: np.ndarray, device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        x = torch.from_numpy(X[i:i + batch_size]).to(device)
        out.append(forward(model, {"x": x}).argmax(1).cpu())
    return torch.cat(out).numpy()


def normalise(X: np.ndarray, scaler, how: str) -> np.ndarray:
    """"real": the scaler fitted on that fold's real training people (what a real new person gets).
    "self": the fake person's own per-channel mean and std (ignores absolute amplitude)."""
    if how == "real":
        return scaler.transform(X)
    if how == "self":
        mean = X.mean(axis=(0, 2), keepdims=True)
        std = X.std(axis=(0, 2), keepdims=True) + 1e-6
        return ((X - mean) / std).astype(np.float32)
    raise ValueError(how)


def score_person(person: dict, frozen: list[tuple], device, how: str = "real") -> dict[str, float]:
    """Accuracy of each frozen network on one fake person's trials."""
    return {name: float((predict_array(model, normalise(person["X"], scaler, how), device) == person["y"]).mean())
            for name, model, scaler, _ in frozen}
