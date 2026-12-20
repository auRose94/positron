"""Straight-through posit quantization of tensors.

Rounding is exact (``decode(encode(x))`` is the nearest posit) and the gradient
is passed through unchanged, the standard quantization-aware training trick.

Weights are divided by a power-of-two scale before rounding and multiplied
back afterwards, so every value a layer multiplies by is an exact dyadic
``scale * posit``.  The scale itself is exact, but it is *not* free: posits
taper, so a value pushed into a neighbouring regime by the scale has fewer
fraction bits to land on.  The scale exists to place each channel's weights
where posits have the most fraction bits, not to preserve them unchanged.
"""

from __future__ import annotations

import torch

from ..format import PositFormat
from ..posit import decode, encode
from .config import PositConfig

_MANTISSA_BITS = {torch.float16: 11, torch.bfloat16: 8, torch.float32: 24, torch.float64: 53}


def pow2_exponent(a: torch.Tensor) -> torch.Tensor:
    """Smallest integer ``e`` with ``|a| <= 2**e`` for each element, as int64.

    So ``a / 2**e`` lands in ``[0.5, 1)`` (or is 0), which is where posits keep
    the most fraction bits.  ``e`` is 0 for zero.
    """
    return torch.frexp(a.to(torch.float64))[1].to(torch.int64)


def output_dtype(x: torch.Tensor, fmt: PositFormat) -> torch.dtype:
    """``x.dtype`` if every posit value fits in it exactly, else float64."""
    if x.dtype in _MANTISSA_BITS and fmt.n - 2 - fmt.es <= _MANTISSA_BITS[x.dtype]:
        return x.dtype
    return torch.float64


class _RoundToPosit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, fmt, grad_fmt, overflow, out_dtype):
        ctx.grad_fmt = grad_fmt
        return decode(encode(x, fmt, overflow), fmt, out_dtype)

    @staticmethod
    def backward(ctx, grad_out):
        if ctx.grad_fmt is not None:
            grad_out = decode(encode(grad_out, ctx.grad_fmt, "saturate"), ctx.grad_fmt, grad_out.dtype)
        return grad_out, None, None, None, None


def quantize(
    x: torch.Tensor,
    fmt: PositFormat,
    overflow: str = "saturate",
    grad_fmt: PositFormat | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Nearest posit to each element, with a straight-through gradient."""
    return _RoundToPosit.apply(x, fmt, grad_fmt, overflow, out_dtype or output_dtype(x, fmt))


def weight_exponents(w: torch.Tensor, cfg: PositConfig) -> torch.Tensor:
    """Power-of-two scale exponents of a weight tensor: one per output channel, or one overall."""
    with torch.no_grad():
        magnitude = w.detach().abs()
        if cfg.per_channel and magnitude.dim() > 1:
            magnitude = magnitude.amax(dim=tuple(range(1, magnitude.dim())), keepdim=True)
        else:
            magnitude = magnitude.amax()
        return pow2_exponent(magnitude)


def bias_exponent(b: torch.Tensor, cfg: PositConfig) -> torch.Tensor:
    """Power-of-two scale exponent of a bias tensor (one for the whole tensor)."""
    with torch.no_grad():
        return pow2_exponent(b.detach().abs().amax())


_below_one_code: dict[PositFormat, int | None] = {}


def below_one_code(fmt: PositFormat) -> int | None:
    """Code of the largest posit below 1 (0x3F for posit8), or None if the format has none."""
    if fmt not in _below_one_code:
        one = int(encode(torch.ones(1, dtype=torch.float64), fmt).item())
        _below_one_code[fmt] = one - 1 if one - 1 > 0 else None
    return _below_one_code[fmt]


def clamp_below_one(posit: torch.Tensor, fmt: PositFormat) -> torch.Tensor:
    """Replace values that rounded to exactly 1 with the largest posit below it.

    A channel's scale divides its largest weight into [0.5, 1), so only that
    one weight can round up to 1.  Left alone it would move the scale by a
    factor of two the next time the scale is computed, and posits taper, so
    re-rounding every weight under the new scale is not a no-op.  Clamping
    keeps the scale a fixed point: quantizing an already quantized layer
    changes nothing, which is what lets a saved file load back exactly.
    """
    code = below_one_code(fmt)
    if code is None:
        return posit
    largest = decode(torch.tensor([code], device=posit.device), fmt).to(posit.dtype)
    at_one = posit >= 1.0
    at_minus_one = posit <= -1.0
    posit = torch.where(at_one, largest, posit)
    return torch.where(at_minus_one, -largest, posit)


def clamp_codes_below_one(codes: torch.Tensor, fmt: PositFormat) -> torch.Tensor:
    """``clamp_below_one`` on codes, so saving and forwarding agree on every weight."""
    code = below_one_code(fmt)
    if code is None:
        return codes
    one = int(encode(torch.ones(1, dtype=torch.float64), fmt).item())
    codes = torch.where(codes == one, torch.tensor(code, dtype=codes.dtype, device=codes.device), codes)
    return torch.where(codes == (1 << fmt.n) - one, torch.tensor((1 << fmt.n) - code, dtype=codes.dtype, device=codes.device), codes)


def quantize_weight(w: torch.Tensor, cfg: PositConfig) -> torch.Tensor:
    """Effective weight: each channel's nearest posits, unscaled.  Differentiable (STE)."""
    exp = weight_exponents(w, cfg).expand(w.shape)
    posit = _RoundToPosit.apply(torch.ldexp(w, -exp), cfg.weight, cfg.gradient, cfg.overflow, None)
    return torch.ldexp(clamp_below_one(posit, cfg.weight), exp)


def quantize_bias(b: torch.Tensor, cfg: PositConfig) -> torch.Tensor:
    """Effective bias: the nearest posits, unscaled.  Differentiable (STE)."""
    exp = bias_exponent(b, cfg)
    posit = _RoundToPosit.apply(torch.ldexp(b, -exp), cfg.weight, cfg.gradient, cfg.overflow, None)
    return torch.ldexp(clamp_below_one(posit, cfg.weight), exp)


def quantize_activation(
    y: torch.Tensor, cfg: PositConfig, scale_exp: torch.Tensor | int, out_dtype: torch.dtype
) -> torch.Tensor:
    """Round accumulated outputs to the activation format (once, after the full sum).

    ``scale_exp`` is the layer's activation scale, ``2**scale_exp``.
    """
    if cfg.activation is None:
        return y.to(out_dtype)
    scale_exp = torch.as_tensor(scale_exp, dtype=torch.int64, device=y.device)
    posit = _RoundToPosit.apply(torch.ldexp(y, -scale_exp), cfg.activation, cfg.gradient, cfg.overflow, out_dtype)
    return torch.ldexp(posit, scale_exp)
