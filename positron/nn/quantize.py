"""Straight-through posit quantization of tensors.

Rounding is exact (``decode(encode(x))`` is the nearest posit) and the gradient
is passed through unchanged, the standard quantization-aware training trick.

Weights are divided by a power-of-two scale before rounding and multiplied
back afterwards, so every value a layer multiplies by is an exact dyadic
``scale * posit``.  The scale itself is exact, but it is *not* free: posits
taper, so a value pushed into a neighbouring regime by the scale has fewer
fraction bits to land on.  The scale exists to place each channel's (or each
group's) weights where posits have the most fraction bits, not to preserve
them unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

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


def holds_exactly(dtype: torch.dtype, fmt: PositFormat) -> bool:
    """Whether a float dtype can represent every value of a posit format."""
    return fmt.n - 2 - fmt.es <= _MANTISSA_BITS.get(dtype, 0)


def output_dtype(x: torch.Tensor, fmt: PositFormat) -> torch.dtype:
    """``x.dtype`` if every posit value fits in it exactly, else float64."""
    return x.dtype if holds_exactly(x.dtype, fmt) else torch.float64


def expand_exponents(exp: torch.Tensor, shape) -> torch.Tensor:
    """Broadcast flattened scale exponents over ``shape``.

    A single exponent scales the whole tensor, one per output channel covers
    ``shape[0]``, and any other count splits the input dimension of a 2-D
    weight into equal groups of ``shape[1] * shape[0] // len(exp)`` inputs.
    """
    exp = torch.as_tensor(exp, dtype=torch.int64)
    shape = tuple(shape)
    if exp.numel() == 1:
        return exp.reshape(())
    if exp.numel() == shape[0]:
        return exp.view(shape[0], *([1] * (len(shape) - 1)))
    groups = exp.numel() // shape[0]
    if len(shape) == 2 and exp.numel() == shape[0] * groups and shape[1] % groups == 0:
        return exp.view(shape[0], groups, 1).expand(shape[0], groups, shape[1] // groups).reshape(shape)
    raise ValueError(f"{exp.numel()} scale exponents do not fit a tensor of shape {shape}")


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
    """Power-of-two scale exponents of a weight tensor.

    One per group of ``cfg.group_size`` inputs, or (by default) one per output
    channel, or one for the whole tensor.
    """
    with torch.no_grad():
        magnitude = w.detach().abs()
        if cfg.group_size is not None:
            if magnitude.dim() != 2 or magnitude.shape[1] % cfg.group_size:
                raise ValueError(
                    f"group_size={cfg.group_size} needs a 2-D weight whose width is a multiple of it, got {tuple(magnitude.shape)}"
                )
            return pow2_exponent(magnitude.unflatten(1, (-1, cfg.group_size)).amax(-1))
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

    A group's scale divides its largest weight into [0.5, 1), so only that one
    weight can round up to 1.  Left alone it would move the scale by a factor
    of two the next time the scale is computed, and posits taper, so
    re-rounding every weight under the new scale is not a no-op.  Clamping
    keeps the scale a fixed point: quantizing an already quantized layer
    changes nothing, which is what lets a saved file load back exactly.
    """
    code = below_one_code(fmt)
    if code is None:
        return posit
    largest = decode(torch.tensor([code], device=posit.device), fmt).to(posit.dtype)
    posit = torch.where(posit >= 1.0, largest, posit)
    return torch.where(posit <= -1.0, -largest, posit)


def clamp_codes_below_one(codes: torch.Tensor, fmt: PositFormat) -> torch.Tensor:
    """``clamp_below_one`` on codes, so saving and forwarding agree on every weight."""
    code = below_one_code(fmt)
    if code is None:
        return codes
    one = int(encode(torch.ones(1, dtype=torch.float64), fmt).item())
    codes = torch.where(codes == one, torch.tensor(code, dtype=codes.dtype, device=codes.device), codes)
    return torch.where(
        codes == (1 << fmt.n) - one, torch.tensor((1 << fmt.n) - code, dtype=codes.dtype, device=codes.device), codes
    )


def scaled_codes(w: torch.Tensor, exponents: torch.Tensor, fmt: PositFormat) -> torch.Tensor:
    """Codes of ``w / 2**exponents``, with each group's largest value kept below 1."""
    normalized = torch.ldexp(w.detach().to(torch.float64), -expand_exponents(exponents, tuple(w.shape)))
    return clamp_codes_below_one(encode(normalized, fmt), fmt)


@dataclass(frozen=True)
class QuantizedWeight:
    """A weight rounded to posits under power-of-two scales, kept as codes.

    Only the codes and scale exponents are held, a byte per posit8 weight;
    the effective weights are decoded when asked for.
    """

    codes: torch.Tensor
    exponents: torch.Tensor
    format: PositFormat
    group_size: int | None

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.codes.shape)

    @property
    def values(self) -> torch.Tensor:
        """The effective weights, float64, wherever the codes are."""
        return torch.ldexp(decode(self.codes, self.format), expand_exponents(self.exponents, self.shape))

    @property
    def stored_bytes(self) -> int:
        """Codes plus one int8 exponent per group."""
        return (self.codes.numel() * self.format.n + 7) // 8 + self.exponents.numel()

    def to(self, device) -> "QuantizedWeight":
        return replace(self, codes=self.codes.to(device), exponents=self.exponents.to(device))


@torch.no_grad()
def quantize_weight_tensor(w: torch.Tensor, fmt: PositFormat, group_size: int | None = None) -> QuantizedWeight:
    """Round-to-nearest: each weight to the nearest posit after its group's power-of-two scale."""
    exponents = weight_exponents(w, PositConfig(weight=fmt, activation=None, group_size=group_size))
    return QuantizedWeight(scaled_codes(w, exponents, fmt), exponents, fmt, group_size)


def quantize_weight(w: torch.Tensor, cfg: PositConfig) -> torch.Tensor:
    """Effective weight: each group's nearest posits, unscaled.  Differentiable (STE)."""
    exp = expand_exponents(weight_exponents(w, cfg), tuple(w.shape))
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
