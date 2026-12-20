"""Training helpers for the demos, the CLI and the tests.

There is nothing posit-specific about the loop itself: posit layers are ordinary
``nn.Module``s, so any optimizer works.  Classification uses cross-entropy.
"""

from __future__ import annotations

import torch
from torch import nn

from .convert import calibrating


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, batch_size: int = 1024) -> torch.Tensor:
    """Logits for every row of ``x``, evaluated in batches."""
    was_training = model.training
    model.eval()
    try:
        return torch.cat([model(batch) for batch in x.split(batch_size)])
    finally:
        model.train(was_training)


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 1024) -> float:
    """Fraction of correctly classified rows."""
    return (predict(model, x, batch_size).argmax(dim=1) == y).double().mean().item()


@torch.no_grad()
def calibrate(model: nn.Module, x: torch.Tensor, batch_size: int = 1024) -> None:
    """Size every posit layer's activation scale from representative inputs (see ``convert.calibrating``)."""
    was_training = model.training
    model.eval()
    try:
        with calibrating(model):
            for batch in x.split(batch_size):
                model(batch)
    finally:
        model.train(was_training)


def fit(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    device: str | torch.device = "cpu",
    seed: int = 0,
    val: tuple[torch.Tensor, torch.Tensor] | None = None,
    verbose: bool = False,
) -> list[dict]:
    """Train a classifier with Adam on cross-entropy; returns per-epoch statistics."""
    device = torch.device(device)
    model.to(device)
    x, y = x.to(device), y.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for index in torch.randperm(len(x), generator=generator).split(batch_size):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x[index]), y[index])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
            seen += len(index)
        entry = {"epoch": epoch, "loss": total / seen, "accuracy": accuracy(model, x, y, batch_size=4096)}
        if val is not None:
            entry["val_loss"] = nn.functional.cross_entropy(predict(model, val[0]), val[1]).item()
            entry["val_accuracy"] = accuracy(model, val[0], val[1])
        history.append(entry)
        if verbose:
            print(_format_epoch(entry))
    return history


def _format_epoch(entry: dict) -> str:
    text = f"epoch {entry['epoch']:3d}  loss {entry['loss']:.4f}  accuracy {entry['accuracy']:.4f}"
    if "val_accuracy" in entry:
        text += f"  val loss {entry['val_loss']:.4f}  val accuracy {entry['val_accuracy']:.4f}"
    return text
