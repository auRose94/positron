"""Posit layers: what they compute, how gradients flow, and how they interoperate with torch."""

import warnings

import pytest
import torch
from torch import nn
import torch.nn.functional as F

import positron as pt
from positron.format import posit8, posit16, posit32
from positron.nn.convert import calibrating, iter_posit_layers
from positron.nn.layers import PositConv2d, PositLinear
from positron.nn.quantize import output_dtype, pow2_exponent, quantize

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")


def is_posit(values: torch.Tensor, fmt) -> bool:
    """True when every value is already an exact posit."""
    return torch.equal(pt.decode(pt.encode(values, fmt), fmt).to(values.dtype), values)


def test_pow2_exponent():
    values = torch.tensor([0.0, 0.1, 0.5, 0.75, 1.0, 1.5, 2.0, 3.9, 1024.0], dtype=torch.float64)
    assert pow2_exponent(values).tolist() == [0, -3, 0, 0, 1, 1, 2, 2, 11]
    scaled = values * torch.ldexp(torch.ones_like(values), -pow2_exponent(values))
    assert torch.all(values <= torch.ldexp(torch.ones_like(values), pow2_exponent(values)))
    assert torch.all((values == 0) | ((scaled >= 0.5) & (scaled < 1.0)))


def test_quantize_is_nearest_posit_with_a_straight_through_gradient():
    x = torch.randn(64, dtype=torch.float64, requires_grad=True)
    rounded = quantize(x, posit8)
    assert is_posit(rounded, posit8)
    rounded.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))

    y = torch.randn(64, requires_grad=True)
    quantize(y, posit8, grad_fmt=posit8).sum().backward()
    assert is_posit(y.grad, posit8)  # gradients can be rounded to posits too


def test_output_dtype_keeps_exactness():
    assert output_dtype(torch.zeros(1), posit16) == torch.float32
    assert output_dtype(torch.zeros(1), posit32) == torch.float64  # 30 significant bits do not fit float32
    assert output_dtype(torch.zeros(1, dtype=torch.bfloat16), posit8) == torch.bfloat16
    assert output_dtype(torch.zeros(1, dtype=torch.bfloat16), posit16) == torch.float64


def test_linear_forward_is_posit_arithmetic():
    torch.manual_seed(0)
    layer = PositLinear(6, 4, config=pt.PositConfig(weight=posit8, activation=posit8))
    x = torch.randn(5, 6)
    y = layer(x)
    assert y.dtype == torch.float32 and y.shape == (5, 4) and is_posit(y, posit8)

    # the same arithmetic by hand: posit inputs, posit weights, one rounding after the sum
    xq = pt.decode(pt.encode(x, posit8), posit8)
    raw = F.linear(xq, layer.effective_weight()) + layer.effective_bias()
    assert torch.equal(y.double(), pt.decode(pt.encode(raw, posit8), posit8))


def test_linear_gradients_follow_the_straight_through_estimator():
    torch.manual_seed(0)
    layer = PositLinear(6, 4, config=pt.PositConfig(weight=posit8, activation=posit8))
    x = torch.randn(5, 6, requires_grad=True)
    layer(x).sum().backward()
    xq = pt.decode(pt.encode(x, posit8), posit8)
    weight = layer.effective_weight()
    assert torch.allclose(x.grad.double(), weight.sum(0).expand(5, 6))
    assert torch.allclose(layer.weight.grad.double(), xq.sum(0).expand(4, 6))
    assert torch.allclose(layer.bias.grad.double(), torch.full((4,), 5.0, dtype=torch.float64))


def test_per_channel_scales_keep_small_channels_precise():
    torch.manual_seed(0)
    channel = PositLinear(64, 3, config=pt.PositConfig(weight=posit8, per_channel=True), bias=False)
    tensor = PositLinear(64, 3, config=pt.PositConfig(weight=posit8, per_channel=False), bias=False)
    with torch.no_grad():
        channel.weight[0] *= 4096.0  # one dominant channel
        tensor.weight.copy_(channel.weight)
    assert channel.weight_exponents().shape == (3, 1)
    assert int(channel.weight_exponents()[0]) > int(channel.weight_exponents()[1])
    assert tensor.weight_exponents().shape == ()

    def error(layer, row):
        return (layer.effective_weight()[row] - layer.weight[row]).abs().mean().item()

    assert error(tensor, 1) > 4 * error(channel, 1)


def test_activation_scale_calibration():
    torch.manual_seed(0)
    layer = PositLinear(4, 3, config=pt.PositConfig(weight=posit8, activation=posit8))
    x = 100.0 * torch.randn(64, 4)
    assert int(layer.act_scale_exp) == 0
    with torch.no_grad(), calibrating(layer):
        layer(x)
    raw = F.linear(pt.decode(pt.encode(x, posit8), posit8), layer.effective_weight()) + layer.effective_bias()
    expected = int(pow2_exponent(raw.abs().max()))
    assert int(layer.act_scale_exp) == expected > 0
    assert layer._calibrating is False
    with torch.no_grad():
        largest = layer(x).abs().max().item()
    assert 2.0 ** (expected - 1) <= largest <= 2.0**expected  # the biggest output sits where posits are finest


def test_float_checkpoints_load_straight_in():
    reference = nn.Linear(6, 4)
    posit = PositLinear(6, 4)
    posit.load_state_dict(reference.state_dict())  # strict, and no activation scale in the checkpoint
    assert torch.equal(posit.weight, reference.weight) and torch.equal(posit.bias, reference.bias)
    with pytest.raises(RuntimeError):  # the other direction carries one key torch does not know
        nn.Linear(6, 4).load_state_dict(posit.state_dict())
    nn.Linear(6, 4).load_state_dict(posit.state_dict(), strict=False)


def test_conv2d_is_posit_arithmetic():
    torch.manual_seed(0)
    layer = PositConv2d(
        config=pt.PositConfig(weight=posit8, activation=posit8), in_channels=2, out_channels=3, kernel_size=3, padding=1
    )
    x = torch.randn(2, 2, 5, 5)
    y = layer(x)
    assert y.shape == (2, 3, 5, 5) and is_posit(y, posit8)
    xq = pt.decode(pt.encode(x, posit8), posit8)
    raw = F.conv2d(xq, layer.effective_weight(), None, layer.stride, layer.padding) + layer.effective_bias().view(-1, 1, 1)
    assert torch.equal(y.double(), pt.decode(pt.encode(raw, posit8), posit8))


def test_weights_only_quantization_keeps_float_outputs():
    torch.manual_seed(0)
    layer = PositLinear(6, 4, config=pt.PositConfig(weight=posit8, activation=None))
    x = torch.randn(5, 6)
    y = layer(x)
    assert y.dtype == torch.float32 and not is_posit(y, posit8)
    expected = (F.linear(x.double(), layer.effective_weight()) + layer.effective_bias()).to(torch.float32)
    assert torch.equal(y, expected)


def test_quantize_model_converts_in_place():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Sequential(nn.Linear(8, 2)))
    checkpoint = model.state_dict()
    x = torch.randn(3, 4)
    pt.quantize_model(model, pt.PositConfig(weight=posit8, activation=posit8))
    assert isinstance(model[0], PositLinear) and isinstance(model[1], nn.ReLU) and isinstance(model[2][0], PositLinear)
    assert [name for name, _ in iter_posit_layers(model)] == ["0", "2.0"]
    assert set(checkpoint) <= set(model.state_dict())  # every original key is still there
    model.load_state_dict(checkpoint)  # strict
    assert is_posit(model(x), posit8)


def test_autocast_is_ignored_inside_layers():
    torch.manual_seed(0)
    layer = PositLinear(6, 4, config=pt.PositConfig(weight=posit8, activation=posit8))
    x = torch.randn(5, 6)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = layer(x)
    assert y.dtype == torch.float32 and torch.equal(y, layer(x)) and is_posit(y, posit8)


def test_posit16_and_posit32_layers():
    for fmt in (posit16, posit32):
        layer = PositLinear(6, 4, config=pt.PositConfig(weight=fmt, activation=fmt))
        y = layer(torch.randn(5, 6))
        assert is_posit(y.double(), fmt)
    assert PositLinear(6, 4, config=pt.PositConfig(weight=posit32, activation=posit32))(torch.randn(5, 6)).dtype == torch.float64


def test_gradient_rounding_changes_the_gradient_but_not_the_forward():
    torch.manual_seed(0)
    plain = PositLinear(6, 4, config=pt.PositConfig(weight=posit8, activation=posit8))
    rounded = PositLinear(6, 4, config=pt.PositConfig(weight=posit8, activation=posit8, gradient=posit8))
    rounded.load_state_dict(plain.state_dict())
    x = torch.randn(5, 6)
    assert torch.equal(plain(x), rounded(x))
    rounded(x).sum().backward()
    assert is_posit(rounded.weight.grad, posit8)


def test_narrow_master_weights_are_flagged():
    # posit32 values have 30 significant bits: a float32 master weight cannot hold them, float64 can
    with pytest.warns(UserWarning, match="float64"):
        PositLinear(4, 4, config=pt.PositConfig(weight=posit32))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PositLinear(4, 4, config=pt.PositConfig(weight=posit32), dtype=torch.float64)
        PositLinear(4, 4, config=pt.PositConfig(weight=posit16))  # 12 bits fit float32 easily


@CUDA
def test_linear_matches_on_cuda():
    torch.manual_seed(0)
    layer = PositLinear(6, 4, config=pt.PositConfig(weight=posit8, activation=posit8))
    x = torch.randn(5, 6)
    cpu_out = layer(x)
    cuda_out = layer.cuda()(x.cuda())
    assert torch.equal(cuda_out.cpu(), cpu_out)
    cuda_out.sum().backward()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
