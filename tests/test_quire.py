"""Fused dot products: the exact quire and its float64 emulation."""

import pytest
import torch

import positron as pt
from positron import posit as P
from positron import reference as ref
from positron.format import PositFormat, posit8, posit16, posit32
from positron.quire import quire_capacity, quire_dot, quire_matmul, round_fraction


def posit_vector(fmt, length, generator, low=-20, high=20):
    """Random posit codes spread over many regimes."""
    exponent = torch.randint(low, high + 1, (length,), generator=generator).double()
    mantissa = torch.empty(length, dtype=torch.float64).uniform_(0.5, 2.0, generator=generator)
    sign = torch.where(torch.rand(length, generator=generator) < 0.5, -1.0, 1.0)
    return P.encode(torch.ldexp(mantissa * sign, exponent), fmt)


@pytest.mark.parametrize("fmt", [posit8, posit16, posit32])
def test_standard_quires_are_16n_bits(fmt):
    assert fmt.quire_bits == 16 * fmt.n


@pytest.mark.parametrize("fmt", [posit8, posit16, posit32, PositFormat(8, 0), PositFormat(16, 3)])
def test_every_quire_holds_at_least_2_to_the_31st_maximal_products(fmt):
    assert quire_capacity(fmt) == 2**31
    assert fmt.quire_unit_exp == -2 * fmt.maxpos_exp  # counting units of minpos**2


@pytest.mark.parametrize("fmt", [posit8, posit16, PositFormat(8, 0), PositFormat(16, 3)])
def test_exact_dot_matches_exact_rational_arithmetic(fmt):
    generator = torch.Generator().manual_seed(1)
    for _ in range(40):
        a, b = posit_vector(fmt, 12, generator), posit_vector(fmt, 12, generator)
        expected = ref.round_rational(ref.dot(a.tolist(), b.tolist(), fmt), fmt)
        assert quire_dot(a, b, fmt, exact=True) == expected


@pytest.mark.parametrize("fmt", [posit8, posit16])
@pytest.mark.parametrize("length", [1, 64, 1024])
def test_float64_accumulation_matches_the_quire(fmt, length):
    generator = torch.Generator().manual_seed(2)
    for _ in range(60):
        a, b = posit_vector(fmt, length, generator, low=-30, high=30), posit_vector(fmt, length, generator, low=-30, high=30)
        assert quire_dot(a, b, fmt) == quire_dot(a, b, fmt, exact=True)


def test_a_sum_the_float64_emulation_cannot_resolve():
    # 2**20 * 0.5 + 2**24 * 0.5 is exactly the midpoint between posit8's 0x7E and 0x7F,
    # so it must round to the even code 0x7E.
    half = P.encode(torch.tensor([0.5], dtype=torch.float64), posit8)
    a, b = torch.tensor([0x7E, 0x7F]), torch.cat([half, half])
    assert quire_dot(a, b, posit8, exact=True) == 0x7E
    # one unit of minpos**2 tips it over the midpoint: 0x7F.
    a, b = torch.cat([a, torch.tensor([0x01])]), torch.cat([b, torch.tensor([0x01])])
    assert quire_dot(a, b, posit8, exact=True) == 0x7F
    # float64 cannot hold 2**-48 next to 2**23 and falls back onto the midpoint.
    assert quire_dot(a, b, posit8) == 0x7E


def test_quire_matmul_agrees_with_the_exact_quire_and_the_layer():
    generator = torch.Generator().manual_seed(3)
    x = posit_vector(posit8, 35, generator, low=-1, high=2).reshape(5, 7)
    # weights in [0.5, 0.9) so the layer's per-tensor scale exponent is 0 and scaling cannot re-round them
    w = P.encode(torch.empty(21, dtype=torch.float64).uniform_(0.5, 0.9, generator=generator).reshape(7, 3), posit8)
    exact = quire_matmul(x, w, posit8, exact=True)
    assert torch.equal(quire_matmul(x, w, posit8), exact)

    layer = pt.PositLinear(7, 3, config=pt.PositConfig(weight=posit8, activation=posit8, per_channel=False), bias=False)
    with torch.no_grad():
        layer.weight.copy_(P.decode(w.T, posit8))
        assert int(layer.weight_exponents()) == 0
    assert torch.equal(P.encode(layer(P.decode(x, posit8)), posit8).to(torch.int64), exact.to(torch.int64))


def test_round_fraction():
    assert round_fraction(ref.value(0x40, posit8), posit8) == 0x40
    midpoint = (ref.value(0x41, posit8) + ref.value(0x42, posit8)) / 2
    assert round_fraction(midpoint, posit8) == 0x42  # tie between odd 0x41 and even 0x42
    assert round_fraction(-midpoint, posit8) == (1 << 8) - 0x42
    assert round_fraction(ref.value(0x40, posit8) / 3, posit8) == 0x33  # 1/3 is nearest to 0.34375
