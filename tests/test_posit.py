"""The fast torch encoder and decoder against the exact reference."""

import math

import pytest
import torch

from positron import posit as P
from positron import reference as ref
from positron.format import PositFormat, parse_format, posit8, posit16, posit32

SMALL_FORMATS = [PositFormat(n, es) for n in range(2, 13) for es in range(4)]
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")


def reference_values(codes, fmt) -> list[float]:
    out = []
    for code in codes:
        value = ref.value(int(code), fmt)
        out.append(math.nan if value is None else float(value))
    return out


def same(a, b) -> bool:
    return all((math.isnan(x) and math.isnan(y)) or x == y for x, y in zip(a, b))


@pytest.mark.parametrize("fmt", SMALL_FORMATS, ids=str)
def test_decode_matches_the_reference_for_every_code(fmt):
    codes = torch.arange(1 << fmt.n, dtype=torch.int64)
    assert same(P.decode(codes, fmt).tolist(), reference_values(range(1 << fmt.n), fmt))


@pytest.mark.parametrize("fmt", SMALL_FORMATS, ids=str)
def test_every_code_round_trips(fmt):
    codes = torch.arange(1 << fmt.n, dtype=torch.int64)
    finite = codes != fmt.nar_code  # NaR has no value to round-trip
    assert torch.equal(P.encode(P.decode(codes[finite], fmt), fmt).to(torch.int64), codes[finite])
    assert P.encode(torch.tensor([math.nan]), fmt).item() == fmt.nar_code


@pytest.mark.parametrize("n, es", [(16, 1), (16, 2), (24, 3), (32, 1), (32, 2), (32, 3)])
def test_wide_formats_match_the_reference(n, es):
    fmt = PositFormat(n, es)
    codes = torch.randint(0, 1 << n, (2000,), generator=torch.Generator().manual_seed(n * 10 + es))
    codes = torch.cat([codes, torch.tensor([0, 1, fmt.nar_code, fmt.maxpos_code, (1 << n) - 1])])
    assert same(P.decode(codes, fmt).tolist(), reference_values(codes.tolist(), fmt))
    assert P.encode(P.decode(codes, fmt), fmt).dtype == torch.int64  # wide codes never go negative


@pytest.mark.parametrize("n, es", [(3, 0), (5, 1), (8, 2), (8, 0), (12, 3), (16, 1), (16, 2), (32, 2), (32, 3)])
def test_encoder_matches_the_exact_rounder(n, es):
    fmt = PositFormat(n, es)
    generator = torch.Generator().manual_seed(n * 100 + es)
    x = torch.cat(
        [
            torch.randn(500, generator=generator, dtype=torch.float64),
            torch.exp(torch.empty(400, dtype=torch.float64).uniform_(-1.2 * fmt.maxpos_exp, 1.2 * fmt.maxpos_exp, generator=generator))
            * torch.sign(torch.randn(400, generator=generator)),
            torch.ldexp(torch.rand(300, dtype=torch.float64), torch.randint(-100, 100, (300,), generator=generator)),
            torch.linspace(-2.0, 2.0, 301, dtype=torch.float64),
        ]
    )
    codes = P.encode(x, fmt).to(torch.int64).tolist()
    for value, code in zip(x.tolist(), codes):
        num, den = value.as_integer_ratio()
        assert code == ref.round_dyadic(num, -den.bit_length() + 1, fmt), value


@pytest.mark.parametrize("n, es", [(8, 2), (8, 0), (8, 1), (6, 2), (4, 0)])
def test_midpoints_round_to_the_even_code(n, es):
    fmt = PositFormat(n, es)
    for codes in (torch.arange(fmt.nar_code), torch.arange(fmt.nar_code + 1, 1 << n)):
        positive = codes[0] == 0  # negative codes count up towards zero
        values = P.decode(codes, fmt)
        midpoints = (values[:-1] + values[1:]) * 0.5  # exactly representable in float64
        rounded = P.encode(midpoints, fmt).to(torch.int64)
        expected = torch.where(codes[:-1] % 2 == 0, codes[:-1], codes[1:])
        assert torch.equal(rounded, expected)
        away = math.inf if positive else -math.inf  # step past the midpoint towards the larger magnitude
        just_past = torch.nextafter(midpoints, torch.full_like(midpoints, away))
        farther = codes[1:] if positive else codes[:-1]  # ...which is the higher code only for positives
        assert torch.equal(P.encode(just_past, fmt).to(torch.int64), farther)


def test_special_values():
    x = torch.tensor([0.0, -0.0, float("nan"), float("inf"), -float("inf"), posit8.maxpos, -posit8.maxpos])
    codes = P.encode(x, posit8)
    assert codes.tolist() == [0, 0, 0x80, 0x7F, 0x81, 0x7F, 0x81]
    assert codes.dtype == torch.uint8
    assert math.isnan(P.decode(torch.tensor([0x80]), posit8).item())
    assert P.decode(torch.tensor([0x00]), posit8).item() == 0.0
    assert math.copysign(1.0, P.decode(torch.tensor([0x00]), posit8).item()) == 1.0  # posit zero is unsigned


def test_overflow_policies():
    x = torch.tensor([posit8.maxpos, posit8.maxpos * 1.5, -posit8.maxpos * 2, 1.0])
    assert P.encode(x, posit8, "saturate").tolist() == [0x7F, 0x7F, 0x81, 0x40]
    assert P.encode(x, posit8, "nar").tolist() == [0x7F, 0x80, 0x80, 0x40]
    with pytest.raises(OverflowError):
        P.encode(x, posit8, "raise")
    with pytest.raises(ValueError):
        P.encode(x, posit8, "explode")
    with pytest.raises(OverflowError):
        P.encode(torch.tensor([float("inf")]), posit8, "raise")


def test_underflow():
    minpos = posit8.minpos
    x = torch.tensor([minpos / 2, minpos / 2 * 0.999999, minpos / 2 * 1.000001, minpos * 1.5, 5e-324], dtype=torch.float64)
    assert P.encode(x, posit8).tolist() == [0x00, 0x00, 0x01, 0x01, 0x00]


def test_headline_numbers_match_the_standard():
    assert (posit8.maxpos, posit8.minpos) == (2.0**24, 2.0**-24)
    assert (posit16.maxpos, posit16.minpos) == (2.0**56, 2.0**-56)
    assert (posit32.maxpos, posit32.minpos) == (2.0**120, 2.0**-120)
    assert (posit8.quire_bits, posit16.quire_bits, posit32.quire_bits) == (128, 256, 512)
    assert PositFormat(8, 2).fraction_bits == 3
    assert PositFormat(8, 1).fraction_bits == 4


def test_shapes_dtypes_and_float32_inputs():
    x = torch.tensor([[0.1, -2.5], [7.0, 0.0]], dtype=torch.float32)
    codes = P.encode(x, posit16)
    assert codes.shape == x.shape and codes.dtype == torch.int64
    assert torch.equal(P.decode(codes, posit16, dtype=torch.float32), P.decode(codes, posit16).to(torch.float32))
    assert P.encode(torch.tensor(1), posit8).shape == ()  # integers are fine too
    assert P.encode(torch.tensor(1), posit8).item() == 0x40
    with pytest.raises(ValueError):
        PositFormat(1, 0)
    with pytest.raises(ValueError):
        PositFormat(8, 4)
    with pytest.raises(ValueError):
        PositFormat(16.0, 2)


def test_lookup_table_matches_the_direct_decoder():
    for fmt in (posit8, posit16, PositFormat(16, 1)):
        codes = torch.arange(1 << fmt.n, dtype=torch.int64)
        direct = P._values(P.decode_parts(codes, fmt))
        assert torch.equal(P._lut(fmt, codes.device), direct)  # the table is built from the direct path


def test_regime():
    codes = torch.tensor([0x00, 0x80, 0x01, 0x20, 0x40, 0x7F, 0xC0, 0x41], dtype=torch.uint8)
    assert P.regime(codes, posit8).tolist() == [0, 0, -6, -1, 0, 6, 0, 0]


def test_parse_format():
    assert parse_format("posit8") == posit8
    assert parse_format("posit16_es1") == PositFormat(16, 1)
    assert parse_format("8x2") == posit8
    assert parse_format("8,1") == PositFormat(8, 1)
    assert parse_format([8, 0]) == PositFormat(8, 0)
    assert parse_format("float32") is None
    assert parse_format("none") is None
    assert parse_format(None) is None
    assert parse_format(posit16) is posit16
    assert posit16.name == "posit16" and PositFormat(8, 1).name == "posit8_es1"
    with pytest.raises(ValueError):
        parse_format("quaternion64")


@CUDA
@pytest.mark.parametrize("fmt", [posit8, posit16, posit32])
def test_cuda_matches_cpu(fmt):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(4096, generator=generator, dtype=torch.float64).cuda()
    assert torch.equal(P.encode(x, fmt).cpu(), P.encode(x.cpu(), fmt))
    codes = torch.randint(0, 1 << fmt.n, (4096,), generator=generator).cuda()
    on_gpu, on_cpu = P.decode(codes, fmt).cpu(), P.decode(codes.cpu(), fmt)
    assert bool(((on_gpu == on_cpu) | (on_gpu.isnan() & on_cpu.isnan())).all())  # NaN for NaR is not equal to itself
