"""The exact reference against the published definition of the posit format.

The Wikipedia formula below is transcribed independently of the library's
decoder (which works on the two's complement magnitude), so agreement between
the two is real evidence and not a tautology.
"""

from fractions import Fraction

import pytest

from positron import reference as ref
from positron.format import PositFormat, posit16, posit32, posit8


def wikipedia_value(code: int, n: int) -> Fraction | None:
    """``((1 - 3s) + f) * 2**((1 - 2s) * (4r + e + s))`` for an ``n``-bit posit with es = 2.

    Field layout and special cases follow the article's prose: the regime is
    ``k`` identical bits plus the opposite bit if any remain, ``r = -k`` for a
    run of 0s and ``r = k - 1`` for a run of 1s; a one-bit exponent reads as
    ``E1 0``; an absent exponent is 0.  Returns None for NaR.
    """
    bits = [(code >> i) & 1 for i in range(n - 1, -1, -1)]  # most significant first
    sign, rest = bits[0], bits[1:]
    if not any(rest):
        return None if sign else Fraction(0)

    run = 0
    for bit in rest:
        if bit != rest[0]:
            break
        run += 1
    regime = run - 1 if rest[0] else -run
    used = run + (1 if run < len(rest) else 0)  # the terminator, when there is one

    exponent_bits = rest[used : used + 2]
    if not exponent_bits:
        exponent = 0  # absent exponent
    elif len(exponent_bits) == 1:
        exponent = 2 * exponent_bits[0]  # a one-bit exponent reads as "E1 0"
    else:
        exponent = 2 * exponent_bits[0] + exponent_bits[1]
    fraction = Fraction(0)
    for i, bit in enumerate(rest[used + 2 :], start=1):
        fraction += Fraction(bit, 2**i)
    return ((1 - 3 * sign) + fraction) * Fraction(2) ** ((1 - 2 * sign) * (4 * regime + exponent + sign))


def test_wikipedia_anchors():
    # the examples listed in the article for the 2022 standard
    assert ref.value(0b00000000, posit8) == 0
    assert ref.value(0b01000000, posit8) == 1
    assert ref.value(0b11000000, posit8) == -1
    assert ref.value(0b00111000, posit8) == Fraction(1, 2)  # "0 01 11 0..."
    assert ref.value(0b00000001, posit8) == Fraction(2) ** -24
    assert ref.value(0b01111111, posit8) == Fraction(2) ** 24
    assert ref.value(0b10000000, posit8) is None  # NaR
    assert ref.value(1, posit16) == Fraction(2) ** -56
    assert ref.value((1 << 15) - 1, posit16) == Fraction(2) ** 56
    assert ref.value(1, posit32) == Fraction(2) ** -120
    assert ref.value((1 << 31) - 1, posit32) == Fraction(2) ** 120


def test_posit8_table():
    # hand-derived entries; 0x7C and 0x7D pin down the truncated one-bit exponent rule
    expected = {
        0x02: Fraction(2) ** -20,
        0x03: Fraction(2) ** -18,
        0x10: Fraction(2) ** -8,
        0x20: Fraction(1, 16),
        0x3F: Fraction(15, 16),
        0x40: Fraction(1),
        0x41: Fraction(9, 8),
        0x47: Fraction(15, 8),
        0x48: Fraction(2),
        0x5F: Fraction(15),
        0x60: Fraction(16),
        0x6F: Fraction(224),
        0x70: Fraction(256),
        0x78: Fraction(4096),
        0x7B: Fraction(32768),
        0x7C: Fraction(65536),  # exponent field is the single bit 0, i.e. e = 0
        0x7D: Fraction(262144),  # exponent field is the single bit 1, i.e. "10", e = 2
        0x7E: Fraction(2) ** 20,
        0x7F: Fraction(2) ** 24,
        0xFF: -(Fraction(2) ** -24),
    }
    for code, value in expected.items():
        assert ref.value(code, posit8) == value, hex(code)


@pytest.mark.parametrize("fmt", [posit8, posit16])
def test_reference_matches_wikipedia_formula_for_every_code(fmt):
    for code in range(1 << fmt.n):
        expected = wikipedia_value(code, fmt.n)
        actual = ref.value(code, fmt)
        assert (expected is None and actual is None) or expected == actual, hex(code)


def test_codes_are_monotonic_and_mirror_negative():
    for n in range(2, 10):
        fmt = PositFormat(n, 2)
        positives = [ref.value(c, fmt) for c in range(fmt.nar_code)]
        assert all(a < b for a, b in zip(positives, positives[1:]))
        for code in range(1, fmt.nar_code):  # negative codes are two's complements
            assert ref.value((1 << n) - code, fmt) == -positives[code]


def test_invalid_code():
    with pytest.raises(ValueError):
        ref.decode_parts(256, posit8)
    with pytest.raises(ValueError):
        ref.decode_parts(-1, posit8)


def test_round_rational_exact_values_round_to_themselves():
    for fmt in (PositFormat(4, 1), posit8):
        for code in range(1 << fmt.n):
            value = ref.value(code, fmt)
            if value is not None:
                assert ref.round_rational(value, fmt) == code, hex(code)


@pytest.mark.parametrize("n, es", [(8, 2), (8, 0), (5, 1)])
def test_round_rational_ties_go_to_the_even_code(n, es):
    fmt = PositFormat(n, es)
    for code in range(fmt.maxpos_code):  # every midpoint between neighbouring positive posits
        midpoint = (ref.value(code, fmt) + ref.value(code + 1, fmt)) / 2
        winner = code if code % 2 == 0 else code + 1
        assert ref.round_rational(midpoint, fmt) == winner, hex(code)
        negative_winner = 0 if winner == 0 else (1 << n) - winner  # symmetric, except zero is unsigned
        assert ref.round_rational(-midpoint, fmt) == negative_winner
        assert ref.round_rational(midpoint + midpoint * Fraction(1, 2**40), fmt) == code + 1
        assert ref.round_rational(midpoint - midpoint * Fraction(1, 2**40), fmt) == code


def test_round_rational_underflow_and_overflow():
    half_minpos = posit8.minpos / 2
    assert ref.round_rational(Fraction(half_minpos), posit8) == 0  # a tie, and 0 is even
    assert ref.round_rational(ref.value(1, posit8) / 3, posit8) == 0
    assert ref.round_rational(ref.value(1, posit8) / 3 * 2, posit8) == 1
    assert ref.round_rational(Fraction(10) ** 30, posit8) == posit8.maxpos_code
    assert ref.round_rational(Fraction(10) ** 30, posit8, "nar") == posit8.nar_code
    assert ref.round_rational(-(Fraction(10) ** 30), posit8, "saturate") == (1 << 8) - posit8.maxpos_code
    with pytest.raises(OverflowError):
        ref.round_rational(Fraction(10) ** 30, posit8, "raise")
    with pytest.raises(ValueError):
        ref.round_rational(Fraction(1), posit8, "explode")


def test_exact_dot():
    fmt = posit8
    code = lambda value: ref.round_rational(Fraction(value), fmt)  # noqa: E731
    a = [code(0.5)] * 3 + [code(1)]
    b = [code(-0.75), code(64), code(0), code(1)]
    assert ref.dot(a, b, fmt) == Fraction(-3, 8) + 32 + 1  # 0.5 * -0.75 + 0.5 * 64 + 0.5 * 0 + 1 * 1
    with pytest.raises(ValueError):
        ref.dot([1, 1], [1], fmt)
    with pytest.raises(ValueError):
        ref.dot([fmt.nar_code], [1], fmt)
