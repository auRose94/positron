"""Posit number formats (Gustafson's Type III unums, as standardized in 2022).

A ``posit<n, es>`` is an ``n``-bit word laid out as::

    sign | regime | exponent (es bits) | fraction

* regime     a run of ``k`` identical bits followed by the opposite bit if room
             remains.  It scales by ``useed**r`` with ``useed = 2**(2**es)``,
             where ``r = k - 1`` for a run of 1s and ``r = -k`` for a run of 0s.
* exponent   an unsigned ``es``-bit integer.  If fewer bits are available the
             field is truncated from the right (missing low bits are zeros).
* fraction   every bit that is left, read as a binary fraction ``f``, giving a
             significand of ``1 + f``.

The value is ``(1 + f) * useed**r * 2**e``.  Negatives are two's complements of
the magnitude, ``0 0...0`` is zero and ``1 0...0`` is NaR ("not a real").

The standard fixes ``es = 2`` for posit8, posit16, posit32 and posit64; ``es``
is a free parameter here so the precision/range trade-off can be explored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch

MAX_BITS = 32
MAX_ES = 3


@dataclass(frozen=True)
class PositFormat:
    """An ``n``-bit posit with ``es`` exponent bits."""

    n: int = 8
    es: int = 2

    def __post_init__(self) -> None:
        for name, value, low, high in (("n", self.n, 2, MAX_BITS), ("es", self.es, 0, MAX_ES)):
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in {low}..{high}, got {value!r}")

    @property
    def useed_exp(self) -> int:
        """log2(useed); one regime step scales the value by ``2 ** useed_exp``."""
        return 1 << self.es

    @property
    def maxpos_exp(self) -> int:
        """log2(maxpos); the largest regime that fits in ``n - 1`` bits."""
        return self.useed_exp * (self.n - 2)

    @property
    def maxpos(self) -> float:
        return 2.0**self.maxpos_exp

    @property
    def minpos(self) -> float:
        return 2.0**-self.maxpos_exp

    @property
    def quire_bits(self) -> int:
        """Width of the matching quire.

        Enough fraction bits to hold every product exactly plus room for at
        least ``2**31`` products of ``maxpos**2``.  Equals the standard's
        ``16 * n`` bits when ``es == 2``.
        """
        return 4 * self.useed_exp * (self.n - 2) + 32

    @property
    def quire_unit_exp(self) -> int:
        """The quire counts units of ``minpos**2 = 2 ** quire_unit_exp``."""
        return -2 * self.maxpos_exp

    @property
    def nar_code(self) -> int:
        return 1 << (self.n - 1)

    @property
    def maxpos_code(self) -> int:
        return (1 << (self.n - 1)) - 1

    @property
    def fraction_bits(self) -> int:
        """Fraction bits available in the widest regime (values near 1)."""
        return max(0, self.n - 3 - self.es)

    @property
    def code_dtype(self) -> torch.dtype:
        """Smallest integer dtype that holds every code as a non-negative number."""
        return torch.uint8 if self.n <= 8 else torch.int64

    @property
    def name(self) -> str:
        return f"posit{self.n}" if self.es == 2 else f"posit{self.n}_es{self.es}"

    def __str__(self) -> str:
        return self.name


posit4_es0 = PositFormat(4, 0)
posit8 = PositFormat(8, 2)
posit8_es0 = PositFormat(8, 0)
posit8_es1 = PositFormat(8, 1)
posit16 = PositFormat(16, 2)
posit16_es1 = PositFormat(16, 1)
posit32 = PositFormat(32, 2)

_LABEL = re.compile(r"^(?:posit)?(\d+)(?:[_ ,x]?(?:es)?(\d+))?$")


def parse_format(text: str | PositFormat | list | tuple | None) -> PositFormat | None:
    """Parse ``"posit8"``, ``"posit16_es1"``, ``"8x2"``, ``"8,2"`` or ``[8, 2]``; ``"float32"``/``"none"`` gives None."""
    if isinstance(text, PositFormat) or text is None:
        return text
    if isinstance(text, (list, tuple)):
        n, es = text
        return PositFormat(int(n), int(es))
    cleaned = text.strip().lower().replace("float32", "").strip()
    if cleaned in ("", "none", "off"):
        return None
    match = _LABEL.match(cleaned)
    if match is None:
        raise ValueError(f"cannot parse a posit format from {text!r}")
    n, es = match.group(1), match.group(2)
    return PositFormat(int(n), 2 if es is None else int(es))
