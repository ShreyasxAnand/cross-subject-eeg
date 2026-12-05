"""One training loop shared by all of our networks.

Batches are dicts with named slots:
    {"x": trials (batch, chans, times), "y": labels (batch,), "subject": person id (batch,)}
"subject" is how per-person accuracy is reported. Plain models (EEGNet, ShallowConvNet)
receive only batch["x"]; a model that sets `takes_batch = True` receives the whole dict,
so later networks can read extra slots without a new loop. The Adapt network (Stage 4) reads
batch["subject"] and looks the person's rest features up in a per-subject table it holds on the
device; a model with a `start_epoch(epoch)` method has it called before each training epoch.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TrialDataset(Dataset):
    """`extra`: optional {slot name: per-trial tensor}; each becomes one more slot of every batch (Adapt v3 passes
    "row", the trial's row in its memory bank). Without it the batches are exactly as before."""

    def __init__(self, X: np.ndarray, y: np.ndarray, subject: np.ndarray, extra: dict | None = None):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)
        self.subject = torch.from_numpy(subject)
        self.extra = {k: torch.as_tensor(v) for k, v in (extra or {}).items()}

    @classmethod
    def from_tensors(cls, X: torch.Tensor, y: torch.Tensor, subject: torch.Tensor,
                     extra: dict | None = None) -> "TrialDataset":
        """Tensors as given (e.g. X already on the GPU, so a large set needs no copy in host memory)."""
        ds = cls.__new__(cls)
        ds.X, ds.y, ds.subject = X, y, subject
        ds.extra = dict(extra or {})
        return ds

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {"x": self.X[i], "y": self.y[i], "subject": self.subject[i],
                **{k: v[i] for k, v in getattr(self, "extra", {}).items()}}


def forward(model: nn.Module, batch: dict) -> torch.Tensor:
    """Baselines take a tensor; later networks can opt into the whole batch."""
    if getattr(model, "takes_batch", False):
        return model(batch)
    return model(batch["x"])


@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    patience: int = 20
    seed: int = 0
    train_eval_stride: int = 0      # > 0: each epoch also logs the loss and accuracy of every stride-th training
                                    # trial in evaluation mode (loss curves; draws no random numbers)


TRAIN_HP = ("epochs", "batch_size", "lr", "weight_decay", "patience", "train_eval_stride")
BACKBONE_HP = ("drop_prob", "F1", "D", "F2", "kernel_length", "depthwise_kernel_length", "pool2_kernel_size")


def split_hp(hp: dict | None) -> tuple[dict, dict]:
    """A hyperparameter override dict -> (TrainConfig fields, EEGNetBackbone arguments). None or {}: no change."""
    hp = dict(hp or {})
    bad = sorted(set(hp) - set(TRAIN_HP) - set(BACKBONE_HP))
    if bad:
        raise ValueError(f"unknown hyperparameter {bad}; known: {TRAIN_HP + BACKBONE_HP}")
    return {k: hp[k] for k in TRAIN_HP if k in hp}, {k: hp[k] for k in BACKBONE_HP if k in hp}


def _to(batch: dict, device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


# Default data path for fit() and make_batches(): True = tensors moved to the device once and
# batches taken by indexing (DeviceBatches); False = the original DataLoader.
ON_DEVICE_DEFAULT = True


class DeviceBatches:
    """Drop-in for `DataLoader(ds, batch_size, shuffle, generator, drop_last)` (num_workers=0) whose
    tensors already sit on the device: each batch is the same dict, taken by indexing.

    The order and the random numbers used match the DataLoader exactly (read from the installed
    torch/utils/data, torch 2.15). Every pass over a DataLoader builds a new iterator. Its
    `__init__` draws one int64 `_base_seed` from the loader's generator (from the global CPU
    generator when there is none). A shuffled pass then draws `randperm(n)` from the generator
    (RandomSampler; with no generator it first seeds a fresh one from the global generator).
    When RandomSampler runs out, it evaluates a second `randperm(n)[:0]` before stopping. So the
    order and the generator's state after every epoch are the same as the DataLoader's
    (checked by tests/test_train_fast.py).
    """

    def __init__(self, ds: TrialDataset, batch_size: int, device, shuffle: bool = False,
                 generator: torch.Generator | None = None, drop_last: bool = False):
        self.t = {"x": ds.X.to(device), "y": ds.y.to(device), "subject": ds.subject.to(device),
                  **{k: v.to(device) for k, v in getattr(ds, "extra", {}).items()}}
        self.n = len(ds.y)
        self.batch_size, self.shuffle, self.generator, self.drop_last = batch_size, shuffle, generator, drop_last
        self.device = device

    def __len__(self):
        return self.n // self.batch_size if self.drop_last else -(-self.n // self.batch_size)

    def __iter__(self):
        torch.empty((), dtype=torch.int64).random_(generator=self.generator)     # DataLoader's _base_seed
        return self._batches()

    def _batches(self):
        bs, n = self.batch_size, self.n
        if self.shuffle:
            g = self.generator
            if g is None:
                g = torch.Generator()
                g.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
            order = torch.randperm(n, generator=g).to(self.device)
            for i in range(len(self)):
                idx = order[i * bs:(i + 1) * bs]
                yield {k: v[idx] for k, v in self.t.items()}
            torch.randperm(n, generator=g)        # RandomSampler's trailing randperm(n)[:num_samples % n]
        else:
            for i in range(len(self)):
                yield {k: v[i * bs:(i + 1) * bs] for k, v in self.t.items()}


def _room_on_device(nbytes: int, device) -> tuple[bool, str]:
    """Is there room for `nbytes` more on the device, keeping headroom for training?"""
    device = torch.device(device)
    if device.type == "cpu":
        return True, "cpu"
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        headroom = max(1 << 30, total // 5)               # 1 GiB or 20% of the card, whichever is larger
        return nbytes <= free - headroom, f"{free / 2**20:.0f} MiB free, {headroom / 2**20:.0f} MiB kept free"
    if device.type == "mps" and hasattr(torch.mps, "recommended_max_memory"):
        free = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
        return nbytes <= free - (1 << 30), f"{free / 2**20:.0f} MiB free, 1024 MiB kept free"
    return False, f"no memory query for {device.type}"


def make_batches(ds: Dataset, batch_size: int, device, shuffle: bool = False,
                 generator: torch.Generator | None = None, drop_last: bool = False,
                 on_device: bool | None = None):
    """DeviceBatches when asked for (default ON_DEVICE_DEFAULT) and the data fit with headroom,
    else the original DataLoader. Either yields the same batches in the same order."""
    on_device = ON_DEVICE_DEFAULT if on_device is None else on_device
    if on_device:
        if not isinstance(ds, TrialDataset):
            print(f"  data path: {type(ds).__name__} is not a TrialDataset; using DataLoader", flush=True)
        else:
            dev = torch.device(device)                           # tensors already there need no more room
            need = sum(t.element_size() * t.nelement() for t in (ds.X, ds.y, ds.subject)
                       if not (t.device.type == dev.type and (dev.index is None or t.device.index == dev.index)))
            ok, why = _room_on_device(need, device)
            if ok:
                return DeviceBatches(ds, batch_size, device, shuffle, generator, drop_last)
            print(f"  data path: {need / 2**20:.0f} MiB does not fit on {device} ({why}); using DataLoader",
                  flush=True)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=generator, drop_last=drop_last)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    preds, ys, subs = [], [], []
    for batch in loader:
        batch = _to(batch, device)
        preds.append(forward(model, batch).argmax(1).cpu())
        ys.append(batch["y"].cpu())
        subs.append(batch["subject"].cpu())
    return torch.cat(preds).numpy(), torch.cat(ys).numpy(), torch.cat(subs).numpy()


@torch.no_grad()
def _eval_pass(model: nn.Module, loader, device) -> tuple[float, float]:
    """One evaluation pass, exactly as `predict` makes it (same batches, same forward calls): (accuracy, mean
    cross-entropy). The accuracy is computed as fit always did (numpy mean of predictions == labels)."""
    model.eval()
    preds, ys, total = [], [], 0.0
    for batch in loader:
        batch = _to(batch, device)
        out = forward(model, batch)
        total += float(nn.functional.cross_entropy(out, batch["y"], reduction="sum"))
        preds.append(out.argmax(1).cpu())
        ys.append(batch["y"].cpu())
    p, y = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return float((p == y).mean()), total / len(y)


@torch.no_grad()
def _train_eval(model: nn.Module, train_dl, stride: int) -> tuple[float, float] | None:
    """Loss and accuracy of every stride-th training trial in evaluation mode, by indexing the device tensors
    (no loader iterator, so no random number is drawn). None when the data are not on the device."""
    if not isinstance(train_dl, DeviceBatches):
        return None
    model.eval()
    idx = torch.arange(0, train_dl.n, stride, device=train_dl.device)
    total, ok = 0.0, 0
    for a in range(0, len(idx), 256):
        batch = {k: v[idx[a:a + 256]] for k, v in train_dl.t.items()}
        out = forward(model, batch)
        total += float(nn.functional.cross_entropy(out, batch["y"], reduction="sum"))
        ok += int((out.argmax(1) == batch["y"]).sum())
    return total / len(idx), ok / len(idx)


def fit(model: nn.Module, train_ds: Dataset, val_ds: Dataset, cfg: TrainConfig, device=None,
        log_every: int = 10, on_device: bool | None = None) -> tuple[nn.Module, dict]:
    """`on_device`: data path (see make_batches); None = ON_DEVICE_DEFAULT. Same batches either way."""
    device = device or get_device()
    torch.manual_seed(cfg.seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    loss_fn = nn.CrossEntropyLoss()

    g = torch.Generator().manual_seed(cfg.seed)
    train_dl = make_batches(train_ds, cfg.batch_size, device, shuffle=True, generator=g, drop_last=True,
                            on_device=on_device)
    val_dl = make_batches(val_ds, 256, device, on_device=on_device)

    best = {"val_acc": -1.0, "epoch": -1}
    best_state = None
    history = []
    for epoch in range(cfg.epochs):
        if hasattr(model, "start_epoch"):         # e.g. the Adapt network draws new rest windows (Stage 4)
            model.start_epoch(epoch)
        model.train()
        total, n = 0.0, 0
        for batch in train_dl:
            batch = _to(batch, device)
            loss = loss_fn(forward(model, batch), batch["y"])
            if hasattr(model, "aux_loss"):             # e.g. the Erase network's subject-head loss (Stage 6)
                loss = loss + model.aux_loss(batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch["y"])
            n += len(batch["y"])
        sched.step()

        val_acc, val_loss = _eval_pass(model, val_dl, device)
        history.append({"epoch": epoch, "train_loss": total / n, "val_acc": val_acc, "val_loss": val_loss})
        if cfg.train_eval_stride > 0:              # after the validation pass (Adapt v3's tables are fresh then)
            te = _train_eval(model, train_dl, cfg.train_eval_stride)
            if te is not None:
                history[-1].update({"train_eval_loss": te[0], "train_eval_acc": te[1]})
        if val_acc > best["val_acc"]:
            best = {"val_acc": val_acc, "epoch": epoch}
            best_state = copy.deepcopy(model.state_dict())
        if log_every and epoch % log_every == 0:
            print(f"  epoch {epoch:3d}  loss {total / n:.4f}  val_acc {val_acc:.3f}")
        if epoch - best["epoch"] >= cfg.patience:
            break

    model.load_state_dict(best_state)
    return model, {"best": best, "history": history}
