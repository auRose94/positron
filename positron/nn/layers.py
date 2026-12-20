"""Drop-in posit replacements for ``nn.Linear`` and ``nn.Conv2d``.

The float parameters stay as the master copy the optimizer sees.  ``forward``
rounds them (and the activations) to posits, multiplies and accumulates in a
wide float, then rounds the output to a posit once, which is what a posit
accelerator with a quire would compute.  Parameter names and shapes are
unchanged, so a float checkpoint loads straight in.
"""

from __future__ import annotations

import contextlib
import warnings

import torch
import torch.nn.functional as F
from torch import nn

from ..format import PositFormat
from ..posit import decode, encode
from .config import PositConfig
from .quantize import (
    _MANTISSA_BITS,
    bias_exponent,
    clamp_codes_below_one,
    pow2_exponent,
    quantize,
    quantize_activation,
    quantize_bias,
    quantize_weight,
    weight_exponents,
)


def _no_autocast(x: torch.Tensor):
    """Force full-precision math even under an outer autocast region."""
    try:
        return torch.autocast(device_type=x.device.type, enabled=False)
    except RuntimeError:  # device types without autocast support
        return contextlib.nullcontext()


class _PositLayer(nn.Module):
    """Shared behaviour of the posit layers.

    Inherit from this *before* the torch layer so its tolerant
    ``_load_from_state_dict`` takes precedence over ``nn.Module``'s.
    """

    posit: PositConfig

    def __init__(self, *args, posit_config: PositConfig | None = None, **kwargs):
        super().__init__(*args, **kwargs)  # nn.Linear or nn.Conv2d
        self.posit = PositConfig() if posit_config is None else posit_config
        self._warn_if_master_weights_are_too_narrow()
        # Activation scale exponent (2**act_scale_exp); 0 means unscaled.
        self.register_buffer("act_scale_exp", torch.zeros((), dtype=torch.int64, device=self.weight.device))
        self._calibrating = False

    def _warn_if_master_weights_are_too_narrow(self) -> None:
        """Wide posits do not fit a float32 master weight, so re-rounding would not be a no-op."""
        bits = self.posit.weight.n - 2 - self.posit.weight.es  # significant bits of the widest regime
        mantissa = _MANTISSA_BITS.get(self.weight.dtype)
        if mantissa is not None and bits > mantissa:
            warnings.warn(
                f"{self.posit.weight} weights carry up to {bits} significant bits, more than a "
                f"{self.weight.dtype} master weight holds; use float64 parameters for exact storage",
                stacklevel=3,
            )

    @classmethod
    def from_module(cls, module: nn.Module, config: PositConfig | None = None):
        """Build a posit layer holding a float module's parameters."""
        raise NotImplementedError

    def weight_exponents(self) -> torch.Tensor:
        return weight_exponents(self.weight, self.posit)

    def bias_exponent(self) -> torch.Tensor:
        return bias_exponent(self.bias, self.posit)

    def weight_codes(self) -> torch.Tensor:
        """Stored form of the weights: posit codes, per output channel divided by ``2**exp``.

        Exactly what ``forward`` multiplies by, so saving a layer stores its real weights.
        """
        exp = self.weight_exponents()
        normalized = torch.ldexp(self.weight.detach(), -exp.expand(self.weight.shape))
        return clamp_codes_below_one(encode(normalized, self.posit.weight), self.posit.weight)

    def bias_codes(self) -> torch.Tensor:
        exp = self.bias_exponent()
        normalized = torch.ldexp(self.bias.detach(), -exp)
        return clamp_codes_below_one(encode(normalized, self.posit.weight), self.posit.weight)

    def effective_weight(self) -> torch.Tensor:
        """The exact values the layer multiplies by: stored posits times each channel's scale."""
        with torch.no_grad():
            return torch.ldexp(decode(self.weight_codes(), self.posit.weight), self.weight_exponents())

    def effective_bias(self) -> torch.Tensor:
        with torch.no_grad():
            return torch.ldexp(decode(self.bias_codes(), self.posit.weight), self.bias_exponent())

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        # A checkpoint written by the plain float layer has no activation scale; default it.
        key = prefix + "act_scale_exp"
        if key not in state_dict:
            state_dict = {**state_dict, key: torch.zeros((), dtype=torch.int64)}
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def _observe(self, y: torch.Tensor) -> None:
        if self._calibrating:
            with torch.no_grad():
                self.act_scale_exp.copy_(torch.maximum(self.act_scale_exp, pow2_exponent(y.detach().abs().amax())))

    def _quantized_inputs(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.posit
        if cfg.activation is None:
            return x
        return quantize(x, cfg.activation, cfg.overflow, cfg.gradient)

    def _finish(self, y: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        self._observe(y)
        return quantize_activation(y, self.posit, self.act_scale_exp, dtype)


class PositLinear(_PositLayer, nn.Linear):
    """``nn.Linear`` whose weights, bias, inputs and outputs are posits."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        config: PositConfig | None = None,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(in_features, out_features, posit_config=config, bias=bias, device=device, dtype=dtype)

    @classmethod
    def from_module(cls, module: nn.Linear, config: PositConfig | None = None) -> "PositLinear":
        new = cls(
            module.in_features,
            module.out_features,
            config,
            bias=module.bias is not None,
            device=module.weight.device,
            dtype=module.weight.dtype,
        )
        new.load_state_dict(module.state_dict())
        return new

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.posit
        with _no_autocast(x):
            x = self._quantized_inputs(x)
            weight = quantize_weight(self.weight, cfg)
            y = F.linear(x.to(cfg.accumulator), weight.to(cfg.accumulator), None)
            if self.bias is not None:
                bias = quantize_bias(self.bias, cfg) if cfg.quantize_bias else self.bias
                y = y + bias.to(cfg.accumulator)
            return self._finish(y, x.dtype)


class PositConv2d(_PositLayer, nn.Conv2d):
    """``nn.Conv2d`` whose weights, bias, inputs and outputs are posits."""

    def __init__(self, config: PositConfig | None = None, bias: bool = True, device=None, dtype=None, **kwargs) -> None:
        super().__init__(posit_config=config, bias=bias, device=device, dtype=dtype, **kwargs)

    @classmethod
    def from_module(cls, module: nn.Conv2d, config: PositConfig | None = None) -> "PositConv2d":
        new = cls(
            config,
            in_channels=module.in_channels,
            out_channels=module.out_channels,
            kernel_size=module.kernel_size,
            stride=module.stride,
            padding=module.padding,
            dilation=module.dilation,
            groups=module.groups,
            padding_mode=module.padding_mode,
            bias=module.bias is not None,
            device=module.weight.device,
            dtype=module.weight.dtype,
        )
        new.load_state_dict(module.state_dict())
        return new

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.posit
        with _no_autocast(x):
            x = self._quantized_inputs(x)
            weight = quantize_weight(self.weight, cfg)
            y = F.conv2d(
                x.to(cfg.accumulator),
                weight.to(cfg.accumulator),
                None,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
            )
            if self.bias is not None:
                bias = quantize_bias(self.bias, cfg) if cfg.quantize_bias else self.bias
                y = y + bias.to(cfg.accumulator).view(1, -1, *([1] * (y.dim() - 2)))  # one value per channel
            return self._finish(y, x.dtype)


POSIT_LAYER_TYPES = (PositLinear, PositConv2d)
