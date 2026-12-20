"""Quantization settings shared by the posit layers."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch

from ..format import PositFormat, parse_format, posit8
from ..posit import OVERFLOW_POLICIES

_DTYPES = {"float32": torch.float32, "float64": torch.float64}
_DTYPE_NAMES = {v: k for k, v in _DTYPES.items()}


@dataclass
class PositConfig:
    """How a layer rounds its weights, activations and gradients.

    * ``weight``       posit format of the weights (never None).
    * ``activation``   posit format of the layer's inputs and outputs; None
                       leaves activations in floating point.
    * ``gradient``     posit format of the gradients flowing back through the
                       layer (a straight-through estimator either way); None
                       keeps gradients in floating point.
    * ``per_channel``  give each output channel its own power-of-two weight
                       scale instead of one scale for the whole tensor.
    * ``group_size``   narrower still: one weight scale per this many inputs
                       (2-D weights only).  Overrides ``per_channel``.  It
                       comes last in the stored spec, so files written before
                       it existed still load.
    * ``quantize_bias`` store the bias as posits too.
    * ``overflow``     what values beyond maxpos become: ``"saturate"``,
                       ``"nar"`` or ``"raise"``.
    * ``accumulator``  dtype of the multiply-accumulate, ``"float64"`` (matches
                       the quire) or ``"float32"`` (faster, very slightly off).
    """

    weight: PositFormat = posit8
    activation: PositFormat | None = posit8
    gradient: PositFormat | None = None
    per_channel: bool = True
    quantize_bias: bool = True
    overflow: str = "saturate"
    accumulator: torch.dtype = torch.float64
    group_size: int | None = None

    def __post_init__(self) -> None:
        self.weight = parse_format(self.weight)
        if self.weight is None:
            raise ValueError("the weight format must be a posit format")
        self.activation = parse_format(self.activation)
        self.gradient = parse_format(self.gradient)
        if self.overflow not in OVERFLOW_POLICIES:
            raise ValueError(f"overflow must be one of {OVERFLOW_POLICIES}, got {self.overflow!r}")
        if self.group_size is not None and (
            isinstance(self.group_size, bool) or not isinstance(self.group_size, int) or self.group_size < 1
        ):
            raise ValueError(f"group_size must be a positive integer or None, got {self.group_size!r}")
        if isinstance(self.accumulator, str):
            if self.accumulator not in _DTYPES:
                raise ValueError(f"accumulator must be float32 or float64, got {self.accumulator!r}")
            self.accumulator = _DTYPES[self.accumulator]
        if self.accumulator not in _DTYPES.values():
            raise ValueError("accumulator must be float32 or float64")

    def to_spec(self) -> list:
        """The settings as a compact list, in field order, for storing in a weight file."""
        spec = []
        for setting in fields(self):
            value = getattr(self, setting.name)
            if isinstance(value, PositFormat):
                value = [value.n, value.es]
            elif isinstance(value, torch.dtype):
                value = _DTYPE_NAMES[value]
            spec.append(value)
        return spec

    @classmethod
    def from_spec(cls, spec: list) -> "PositConfig":
        """Rebuild from :meth:`to_spec` (settings missing from an older spec take their defaults)."""
        return cls(*spec, *[None] * (len(fields(cls)) - len(spec)))
