"""Inference-only posit layers: the weights live as codes and are decoded on the fly.

A training layer keeps float master weights and quantizes them in every
forward.  These keep only the codes, so a posit8 model occupies a byte per
weight, and decode them when called.  ``compute_dtype`` must hold every value
of the format exactly: bfloat16 does for posit8, float32 for posit16.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..format import PositFormat
from ..posit import decode
from .quantize import expand_exponents, holds_exactly, quantize_weight_tensor

_STORAGE = ((8, torch.uint8), (16, torch.int16), (32, torch.int32))


def default_compute_dtype(dtype: torch.dtype, fmt: PositFormat) -> torch.dtype:
    """``dtype`` if it holds every value of ``fmt`` exactly, else float32."""
    return dtype if holds_exactly(dtype, fmt) else torch.float32


class PositWeightLinear(nn.Module):
    """``nn.Linear`` compatible layer whose weight is stored only as posit codes."""

    def __init__(
        self,
        codes: torch.Tensor,
        exponents: torch.Tensor,
        fmt: PositFormat,
        bias: torch.Tensor | None = None,
        compute_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if not holds_exactly(compute_dtype, fmt):
            raise ValueError(f"{compute_dtype} cannot hold {fmt} values exactly; use a wider compute_dtype")
        self.format = fmt
        self.compute_dtype = compute_dtype
        self._mask = (1 << fmt.n) - 1
        storage = next(dtype for bits, dtype in _STORAGE if fmt.n <= bits)
        codes = codes.detach()
        if codes.dtype != storage:  # codes above the signed range wrap to their bit pattern and are unmasked on the way out
            codes = codes.to(torch.int64).to(storage)
        self.register_buffer("weight_codes", codes)  # codes already in their stored form are kept, not copied
        self.register_buffer("weight_exponents", exponents.detach().to(torch.int16))
        self.register_buffer("bias", None if bias is None else bias.detach().to(compute_dtype).clone())

    @classmethod
    def from_linear(cls, linear, fmt: PositFormat, group_size: int | None = None, compute_dtype=None) -> "PositWeightLinear":
        """Quantize ``linear``'s weight round-to-nearest and keep only the codes."""
        source = linear.weight.detach()
        dtype = compute_dtype or default_compute_dtype(source.dtype, fmt)
        quantized = quantize_weight_tensor(source, fmt, group_size)
        return cls(quantized.codes, quantized.exponents, fmt, getattr(linear, "bias", None), dtype)

    @property
    def in_features(self) -> int:
        return self.weight_codes.shape[1]

    @property
    def out_features(self) -> int:
        return self.weight_codes.shape[0]

    @property
    def stored_bytes(self) -> int:
        return self.weight_codes.numel() * self.weight_codes.element_size() + self.weight_exponents.numel() * 2

    @property
    def weight(self) -> torch.Tensor:
        """The effective weights, decoded from the codes."""
        codes = self.weight_codes.to(torch.int64) & self._mask
        exponents = expand_exponents(self.weight_exponents.to(torch.int64), tuple(codes.shape))
        return torch.ldexp(decode(codes, self.format), exponents).to(self.compute_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, self.weight, bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, format={self.format.name}, compute_dtype={self.compute_dtype}"


def set_submodule(model: nn.Module, name: str, replacement: nn.Module) -> None:
    """Replace the module at ``name`` (dotted path as in ``named_modules``) by ``replacement``."""
    parent, _, attribute = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, attribute, replacement)


@torch.no_grad()
def freeze_from_stored(
    model: nn.Module, stored: dict, compute_dtype: torch.dtype | None = None, aside: dict | None = None
) -> int:
    """Replace the linears named in ``stored`` by codes-only layers holding exactly those codes.

    ``stored`` maps a module name to ``(codes, format, scale_exponents)``, the
    way a weight file keeps them (see :func:`positron.nn.stored_codes`), so
    nothing is rounded again.  Returns the stored bytes.  ``aside``, a dict,
    receives the linears that were replaced with their weights untouched, to
    be put back with :func:`positron.nn.set_submodule`.

    Each layer sits where the one it replaces did, and codes already in their
    stored form are shared rather than copied, so freezing costs no memory
    beyond what the codes took.
    """
    total = 0
    for name, module in list(model.named_modules()):
        if name not in stored:
            continue
        codes, fmt, exponents = stored[name]
        dtype = compute_dtype or default_compute_dtype(module.weight.dtype, fmt)
        device = module.weight.device
        frozen = PositWeightLinear(codes.to(device), exponents.to(device), fmt, getattr(module, "bias", None), dtype)
        set_submodule(model, name, frozen)
        if aside is not None:
            aside[name] = module
        total += frozen.stored_bytes
    return total


@torch.no_grad()
def freeze_model(
    model: nn.Module,
    fmt: PositFormat,
    group_size: int | None = 128,
    skip: tuple[str, ...] = ("lm_head",),
    compute_dtype: torch.dtype | None = None,
) -> int:
    """Replace every ``nn.Linear`` under ``model`` by a codes-only posit layer.  Returns the stored bytes.

    Each weight is quantized round-to-nearest from the module's current
    weight, one module at a time, so only that module's codes need extra memory.
    """
    stored = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and not any(pattern in name for pattern in skip):
            frozen = PositWeightLinear.from_linear(module, fmt, group_size, compute_dtype)
            set_submodule(model, name, frozen)
            stored += frozen.stored_bytes
    return stored
