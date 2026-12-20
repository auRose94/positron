"""Exact pure-Python reference implementations.

These transcribe the format definition directly and use exact rational
arithmetic.  They are deliberately slow and dependency-free: the fast torch
path in :mod:`positron.posit` is validated against them in the test suite, and
the exact quire in :mod:`positron.quire` is built on them.
"""

from __future__ import annotations

from fractions import Fraction

from .format import PositFormat


def decode_parts(code: int, fmt: PositFormat) -> tuple[int, int, int, int, int] | None:
    """Split a code into ``(sign, regime, exponent, fraction, fraction_bits)``.

    Returns None for zero and NaR, which have no regime.
    """
    n, es = fmt.n, fmt.es
    if not 0 <= code < 1 << n:
        raise ValueError(f"code {code} does not fit in {n} bits")
    if code == fmt.nar_code:  # sign bit 1 and nothing else: "not a real"
        return None
    sign = code >> (n - 1)
    mag = code if sign == 0 else (1 << n) - code
    if mag == 0:
        return None

    # regime: a run of identical bits, then the opposite bit if any are left
    first = (mag >> (n - 2)) & 1
    run, pos = 0, n - 2
    while pos >= 0 and ((mag >> pos) & 1) == first:
        run += 1
        pos -= 1
    if pos >= 0:
        pos -= 1
    regime = run - 1 if first else -run

    # exponent: up to es bits, missing low bits are zeros
    exponent, taken = 0, 0
    while pos >= 0 and taken < es:
        exponent = (exponent << 1) | ((mag >> pos) & 1)
        taken += 1
        pos -= 1
    exponent <<= es - taken

    # fraction: all remaining bits
    fraction_bits = pos + 1
    fraction = mag & ((1 << fraction_bits) - 1)
    return sign, regime, exponent, fraction, fraction_bits


def value(code: int, fmt: PositFormat) -> Fraction | None:
    """Exact value of a code; None for NaR."""
    parts = decode_parts(code, fmt)
    if parts is None:
        return None if code == fmt.nar_code else Fraction(0)
    sign, regime, exponent, fraction, fraction_bits = parts
    magnitude = Fraction((1 << fraction_bits) + fraction, 1 << fraction_bits)
    magnitude *= Fraction(2) ** (fmt.useed_exp * regime + exponent)
    return -magnitude if sign else magnitude


def round_rational(v: Fraction, fmt: PositFormat, overflow: str = "saturate") -> int:
    """Code of the posit nearest to the exact rational ``v``, ties to even code."""
    if overflow not in ("saturate", "nar", "raise"):
        raise ValueError(f"unknown overflow policy {overflow!r}")
    if v == 0:
        return 0
    negative, v = v < 0, abs(v)

    # largest positive code whose value is <= v (codes are monotonic)
    low, high = 0, fmt.maxpos_code
    while low < high:
        mid = (low + high + 1) // 2
        if value(mid, fmt) <= v:
            low = mid
        else:
            high = mid - 1
    code = low

    if value(code, fmt) == v:
        result = code
    elif code == fmt.maxpos_code:  # above maxpos
        if overflow == "raise":
            raise OverflowError(f"{v} is outside the {fmt} range")
        result = fmt.nar_code if overflow == "nar" else code
    else:
        midpoint = (value(code, fmt) + value(code + 1, fmt)) / 2
        round_up = v > midpoint or (v == midpoint and code % 2 == 1)
        result = code + round_up

    if negative and result not in (0, fmt.nar_code):
        result = (1 << fmt.n) - result
    return result


def round_dyadic(num: int, exp2: int, fmt: PositFormat, overflow: str = "saturate") -> int:
    """Code of the posit nearest to the exact dyadic rational ``num * 2**exp2``."""
    return round_rational(Fraction(num) * Fraction(2) ** exp2, fmt, overflow)


def dot(a_codes, b_codes, fmt: PositFormat) -> Fraction:
    """Exact dot product of two vectors of posit codes (what a quire accumulates)."""
    if len(a_codes) != len(b_codes):
        raise ValueError("vectors must have the same length")
    total = Fraction(0)
    for a, b in zip(a_codes, b_codes):
        va, vb = value(a, fmt), value(b, fmt)
        if va is None or vb is None:
            raise ValueError("NaR is not a valid quire operand")
        total += va * vb
    return total
