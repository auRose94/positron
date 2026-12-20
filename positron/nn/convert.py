"""Turning float models into posit models."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from torch import nn

from .config import PositConfig
from .layers import POSIT_LAYER_TYPES, PositConv2d, PositLinear


def quantize_model(model: nn.Module, config: PositConfig | None = None) -> nn.Module:
    """Replace every ``nn.Linear`` and ``nn.Conv2d`` in place with its posit twin.

    Parameters are copied and names are kept, so ``state_dict`` keys do not
    change.  Submodules are handled recursively; other module types are left alone.
    """
    for name, child in list(model.named_children()):
        if isinstance(child, POSIT_LAYER_TYPES):
            continue
        if isinstance(child, nn.Linear):
            setattr(model, name, PositLinear.from_module(child, config))
        elif isinstance(child, nn.Conv2d):
            setattr(model, name, PositConv2d.from_module(child, config))
        else:
            quantize_model(child, config)
    return model


def iter_posit_layers(model: nn.Module) -> Iterator[tuple[str, PositLinear | PositConv2d]]:
    for name, module in model.named_modules():
        if isinstance(module, POSIT_LAYER_TYPES):
            yield name, module


@contextmanager
def calibrating(model: nn.Module) -> Iterator[None]:
    """While active, each posit layer sizes its activation scale from the outputs it sees.

    Feed representative data through the model inside this context (without
    gradients) and every posit layer sets ``act_scale_exp`` so its largest
    output lands in ``[0.5, 1)``, where posits have the most fraction bits.
    """
    layers = [module for _, module in iter_posit_layers(model)]
    for module in layers:
        module._calibrating = True
    try:
        yield
    finally:
        for module in layers:
            module._calibrating = False
