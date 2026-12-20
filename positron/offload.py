"""Running models that are larger than the device's memory, one decoder block at a time."""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """The transformer's decoder blocks: the parameter-heavy ``nn.ModuleList`` with the most weights."""
    best = None
    for module in model.modules():
        if isinstance(module, nn.ModuleList) and len(module) > 1:
            size = sum(parameter.numel() for parameter in module.parameters())
            if size and (best is None or size > best[0]):
                best = (size, module)
    if best is None:
        raise ValueError("found no list of decoder layers in the model")
    return best[1]


@contextmanager
def layers_on_cpu(model: nn.Module, device):
    """While active, each decoder block is moved onto ``device`` just for its own forward.

    Everything else in the model is moved onto ``device`` once.  This lets a
    model larger than the device's memory run, at the cost of streaming every
    block across for each forward pass.  Afterwards the blocks are back on the CPU.
    """
    device = torch.device(device)
    layers = decoder_layers(model)
    inside = {id(tensor) for tensor in list(layers.parameters()) + list(layers.buffers())}  # codes-only layers hold buffers
    for tensor in list(model.parameters()) + list(model.buffers()):
        if id(tensor) not in inside:
            tensor.data = tensor.data.to(device)
    layers.to("cpu")

    def before(module, args):
        module.to(device)
        return args

    def after(module, args, output):
        module.to("cpu")
        return output

    handles = [layer.register_forward_pre_hook(before) for layer in layers]
    handles += [layer.register_forward_hook(after) for layer in layers]
    try:
        yield layers
    finally:
        for handle in handles:
            handle.remove()
