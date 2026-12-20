"""Running models that are larger than the device's memory, one decoder block at a time."""

from __future__ import annotations

import os
import sys
import threading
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
    block across for each forward pass.  A block's own tensors never leave
    the CPU: only the copies on ``device`` come and go, so nothing accumulates
    in host memory however many passes run.  Afterwards the blocks are back on
    the CPU, untouched.
    """
    device = torch.device(device)
    layers = decoder_layers(model)
    inside = {id(tensor) for tensor in list(layers.parameters()) + list(layers.buffers())}  # codes-only layers hold buffers
    for tensor in list(model.parameters()) + list(model.buffers()):
        if id(tensor) not in inside:
            tensor.data = tensor.data.to(device)
    layers.to("cpu")
    home: dict[int, torch.Tensor] = {}

    def tensors(module):
        return list(module.parameters()) + list(module.buffers())

    def before(module, args):
        for tensor in tensors(module):
            home[id(tensor)] = tensor.data
            tensor.data = tensor.data.to(device)
        return args

    def after(module, args, output):
        for tensor in tensors(module):
            tensor.data = home.pop(id(tensor))
        return output

    handles = [layer.register_forward_pre_hook(before) for layer in layers]
    handles += [layer.register_forward_hook(after) for layer in layers]
    try:
        yield layers
    finally:
        for handle in handles:
            handle.remove()


def _available_bytes() -> int | None:
    """Memory the system can hand out right now, Linux's ``MemAvailable``; None where there is no such figure."""
    try:
        with open("/proc/meminfo") as file:
            for line in file:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


@contextmanager
def available_memory_floor(gigabytes: float):
    """End this process if the system's available memory falls below ``gigabytes``.

    A run that outgrows its machine would otherwise trip the kernel's OOM
    killer, which chooses its victim across the whole system and may take an
    unrelated service down with the run.  This way only the run dies, and says
    why.  Linux only; elsewhere, or with ``0``, it does nothing.
    """
    floor = float(gigabytes) * 1e9
    if floor <= 0 or _available_bytes() is None:
        yield
        return
    stop = threading.Event()

    def watch():
        while not stop.wait(0.5):
            available = _available_bytes()
            if available is None:
                return
            if available < floor:
                print(
                    f"\npositron: stopping, {available / 1e9:.1f} GB of memory left is under the floor of {gigabytes:g} GB",
                    file=sys.stderr,
                    flush=True,
                )
                stop.set()
                os._exit(3)  # nothing else can be counted on to release memory in time

    thread = threading.Thread(target=watch, daemon=True, name="positron-memory-floor")
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
