"""Torch implementation of posit encoding and decoding.

Everything here is a pure function over tensors: codes are integer tensors and
values are floats.  All routines run unchanged on CPU or CUDA.  Posit values
with up to 32 bits are exactly representable in float64, so the encoder rounds
through float64 without a second rounding error.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .format import PositFormat

OVERFLOW_POLICIES = ("saturate", "nar", "raise")
_LUT_MAX_BITS = 16
_lut_cache: dict[tuple[PositFormat, torch.device], torch.Tensor] = {}


@dataclass(frozen=True)
class PositParts:
    """Decoded code fields as int64 tensors.

    ``value = (-1) ** sign * mant * 2 ** exp2``.  Zero and NaR both have
    ``mant == 0`` and are told apart by ``sign``.
    """

    sign: torch.Tensor
    regime: torch.Tensor
    mant: torch.Tensor
    exp2: torch.Tensor


@torch.no_grad()
def decode_parts(codes: torch.Tensor, fmt: PositFormat) -> PositParts:
    n, es = fmt.n, fmt.es
    c = torch.as_tensor(codes).to(torch.int64)
    sign = c >> (n - 1)
    mag = torch.where(c == fmt.nar_code, 0, torch.where(sign == 1, (1 << n) - c, c))

    # regime: count the run of bits equal to the top one
    top = (mag >> (n - 2)) & 1
    run = torch.zeros_like(c)
    active = torch.ones_like(c, dtype=torch.bool)
    for i in range(n - 1):
        active = active & (((mag >> (n - 2 - i)) & 1) == top)
        run += active.to(torch.int64)
    regime = torch.where(top == 1, run - 1, -run)

    # the run is followed by a terminator bit unless it reached the end
    rest = (n - 1) - (run + (run < n - 1).to(torch.int64))
    ebits = torch.clamp_max(rest, es)
    fbits = rest - ebits
    exponent = ((mag >> fbits) & ((1 << ebits) - 1)) << (es - ebits)
    mant = torch.where(mag == 0, 0, (1 << fbits) + (mag & ((1 << fbits) - 1)))
    exp2 = (regime << es) + exponent - fbits
    return PositParts(sign, regime, mant, exp2)


def _values(parts: PositParts) -> torch.Tensor:
    v = torch.ldexp(parts.mant.to(torch.float64), parts.exp2)
    return torch.where(parts.sign == 1, -v, v)


def _lut(fmt: PositFormat, device: torch.device) -> torch.Tensor | None:
    """Value table for every code, built once per (format, device)."""
    if fmt.n > _LUT_MAX_BITS:
        return None
    device = torch.device(device)
    key = (fmt, device)
    if key not in _lut_cache:
        codes = torch.arange(1 << fmt.n, dtype=torch.int64)
        _lut_cache[key] = _values(decode_parts(codes, fmt)).to(device)
    return _lut_cache[key]


@torch.no_grad()
def decode(codes: torch.Tensor, fmt: PositFormat, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Values of posit codes; NaR decodes to NaN.  Shapes and device are preserved."""
    codes = torch.as_tensor(codes)
    table = _lut(fmt, codes.device)
    if table is not None:
        values = table[codes.long()]
    else:
        values = _values(decode_parts(codes, fmt))
    nan = torch.full_like(values, float("nan"))
    return torch.where(codes == fmt.nar_code, nan, values).to(dtype)


def _magnitude_values(code: torch.Tensor, fmt: PositFormat) -> torch.Tensor:
    """Values of non-negative magnitude codes below the NaR code."""
    table = _lut(fmt, code.device)
    if table is not None:
        return table[code]
    return _values(decode_parts(code, fmt))


def _encode_positive(a: torch.Tensor, fmt: PositFormat) -> tuple[torch.Tensor, torch.Tensor]:
    """Round positive finite magnitudes to codes; returns ``(codes, overflow_mask)``.

    Works out the regime, exponent and fraction fields directly, which yields
    the code just below ``a`` (or ``a`` itself when it is representable), then
    compares against the exact midpoint with the next code.
    """
    n, es = fmt.n, fmt.es
    t, kmax = n - 1, n - 2
    mant, exp = torch.frexp(a)  # a = mant * 2**exp with 0.5 <= mant < 1
    p = exp.to(torch.int64) - 1  # 2**p <= a < 2**(p+1)
    frac = 2.0 * mant - 1.0  # a / 2**p - 1, exact, in [0, 1)
    regime = p >> es  # floor(p / 2**es)
    exponent = p - (regime << es)  # in [0, 2**es)

    low = regime < -kmax  # below minpos: round between 0 and minpos
    k = torch.clamp(regime, -kmax, kmax)
    run = torch.where(k >= 0, k + 1, -k)  # length of the identical-bit run
    rest = torch.where(run < t, t - run - 1, 0)  # bits left after regime and terminator
    ebits = torch.clamp_max(rest, es)
    fbits = rest - ebits
    regime_field = torch.where(k >= 0, ((1 << run) - 1) << (t - run), 1 << rest)
    exponent_field = (exponent >> (es - ebits)) << fbits
    fraction_field = torch.floor(frac * (1 << fbits)).to(torch.int64)
    code = torch.where(low, 0, regime_field | exponent_field | fraction_field)

    below = _magnitude_values(code, fmt)
    at_top = code == fmt.maxpos_code
    exact = a == below
    overflow = at_top & ~exact
    above = _magnitude_values(torch.where(at_top, code - 1, code + 1), fmt)
    midpoint = (below + above) * 0.5
    round_up = (a > midpoint) | ((a == midpoint) & ((code & 1) == 1))
    code = torch.where(exact | overflow, code, code + round_up)
    return code, overflow


@torch.no_grad()
def encode(x: torch.Tensor, fmt: PositFormat, overflow: str = "saturate") -> torch.Tensor:
    """Codes of the posits nearest to ``x`` (ties to even).

    ``overflow`` decides what happens to magnitudes above maxpos (and infinities):
    ``"saturate"`` clamps to plus or minus maxpos, ``"nar"`` gives NaR and
    ``"raise"`` raises ``OverflowError``.  NaN always encodes as NaR.
    """
    if overflow not in OVERFLOW_POLICIES:
        raise ValueError(f"overflow must be one of {OVERFLOW_POLICIES}, got {overflow!r}")
    x = torch.as_tensor(x).to(torch.float64)
    n = fmt.n
    finite = torch.isfinite(x)
    todo = finite & (x != 0)
    # park the non-finite and zero entries on 1.0 so the field arithmetic is harmless
    magnitude = torch.where(todo, x.abs(), torch.ones_like(x))
    code, overflowed = _encode_positive(magnitude, fmt)
    negative = torch.signbit(x) & (code != 0)
    code = torch.where(negative, (1 << n) - code, code)
    if overflow == "raise" and bool(overflowed.any() | torch.isinf(x).any()):
        raise OverflowError(f"{int(overflowed.sum() + torch.isinf(x).sum())} value(s) are outside the {fmt} range")
    clamped = torch.where(overflowed & (overflow == "nar"), torch.full_like(code, fmt.nar_code), code)
    result = torch.where(todo, clamped, torch.where(finite, 0, fmt.nar_code))  # zero, or NaN
    if overflow == "saturate":
        result = torch.where(torch.isposinf(x), fmt.maxpos_code, result)
        result = torch.where(torch.isneginf(x), (1 << n) - fmt.maxpos_code, result)
    return result.to(fmt.code_dtype)


@torch.no_grad()
def regime(codes: torch.Tensor, fmt: PositFormat) -> torch.Tensor:
    """Regime ``r`` of each code; 0 for zero and NaR, which have none."""
    parts = decode_parts(codes, fmt)
    return torch.where(parts.mant == 0, 0, parts.regime)
