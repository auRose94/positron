"""The quire: exact fused dot products for posits.

A ``quire<n>`` is a ``16 * n``-bit two's complement integer counting units of
``minpos**2``.  Every product of two posits is an exact multiple of that unit,
so a whole dot product can be accumulated with no rounding at all and rounded
to a posit exactly once at the end.  That single rounding is what gives posit
neural networks their accuracy at low precision.

``exact=True`` accumulates with Python integers (the real thing, CPU only and
slow).  The default accumulates in float64, which is bit-identical to the
quire for all but astronomically rare inputs and is what the layers use.
"""

from __future__ import annotations

from fractions import Fraction

import torch

from . import reference
from .format import PositFormat
from .posit import decode, encode


def quire_capacity(fmt: PositFormat) -> int:
    """How many products of ``maxpos * maxpos`` the quire can hold before it overflows."""
    return 1 << (fmt.quire_bits - 1 - (2 * fmt.maxpos_exp - fmt.quire_unit_exp))


def round_fraction(v: Fraction, fmt: PositFormat, overflow: str = "saturate") -> int:
    """Round an exact rational to the nearest posit (ties to even)."""
    return reference.round_rational(v, fmt, overflow)


@torch.no_grad()
def quire_dot(a, b, fmt: PositFormat, exact: bool = False) -> int:
    """Code of ``sum(a_i * b_i)`` for two vectors of codes, rounded once."""
    if exact:
        a_codes = torch.as_tensor(a).to(torch.int64).cpu().tolist()
        b_codes = torch.as_tensor(b).to(torch.int64).cpu().tolist()
        return round_fraction(reference.dot(a_codes, b_codes, fmt), fmt)
    total = (decode(a, fmt) * decode(b, fmt)).sum()
    return int(encode(total, fmt).item())


@torch.no_grad()
def quire_matmul(
    a, b, fmt: PositFormat, exact: bool = False, accumulator: torch.dtype = torch.float64
) -> torch.Tensor:
    """Codes of ``a @ b`` rounded once per element; ``a`` is ``(..., k)`` and ``b`` is ``(k, out)``."""
    if not exact:
        return encode(decode(a, fmt).to(accumulator) @ decode(b, fmt).to(accumulator), fmt)
    a_codes = torch.as_tensor(a).to(torch.int64).cpu()
    b_codes = torch.as_tensor(b).to(torch.int64).cpu()
    rows = a_codes.reshape(-1, a_codes.shape[-1]).tolist()
    cols = b_codes.T.tolist()
    out = torch.empty((len(rows), len(cols)), dtype=torch.int64)
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            out[i, j] = round_fraction(reference.dot(row, col, fmt), fmt)
    return out.reshape(*a_codes.shape[:-1], b_codes.shape[1]).to(fmt.code_dtype)
