"""Post-training quantization of pretrained models to posit weights.

Weights only: activations keep their float dtype.  Round-to-nearest under
power-of-two scales is a pure function of each weight tensor.  GPTQ
(Frantar et al., 2023) also takes calibration inputs: it rounds a weight
matrix column by column and adds each column's rounding error onto the
columns that follow, chosen to cancel it on the calibration data.

Layers of the same shape are processed together, one batched matrix per
shape, which makes the column loop cheap: a transformer's layers share shapes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import nn

from .format import PositFormat
from .nn.quantize import (
    QuantizedWeight,
    clamp_codes_below_one,
    expand_exponents,
    holds_exactly,
    quantize_weight_tensor,
)
from .posit import decode, encode


def target_linears(model: nn.Module, skip: tuple[str, ...] = ("lm_head",)) -> dict[str, nn.Linear]:
    """Every ``nn.Linear`` under ``model`` whose name contains none of ``skip``.

    The language-model head is skipped by default: it is tied to the
    vocabulary and small next to the rest, and rounding it hurts most.
    """
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and not any(pattern in name for pattern in skip)
    }


@dataclass(frozen=True)
class UniformWeight:
    """A weight rounded to a symmetric uniform integer grid (the baseline posits compete with).

    Like :class:`QuantizedWeight` it holds codes and scales; ``values`` dequantizes them.
    """

    codes: torch.Tensor  # integers up to ``2**(bits - 1) - 1`` in magnitude
    bits: int
    scales: torch.Tensor  # one float32 scale per output channel or per group
    group_size: int | None
    format: None = None  # not a posit; same interface as QuantizedWeight

    @property
    def values(self) -> torch.Tensor:
        return self.codes * _expand_scales(self.scales, tuple(self.codes.shape), self.group_size)

    @property
    def stored_bytes(self) -> int:
        return (self.codes.numel() * self.bits + 7) // 8 + 2 * self.scales.numel()

    def to(self, device) -> "UniformWeight":
        return replace(self, codes=self.codes.to(device), scales=self.scales.to(device))


def _expand_scales(scales: torch.Tensor, shape: tuple[int, int], group_size: int | None) -> torch.Tensor:
    """One scale per row, or one per group of ``group_size`` columns, broadcast over a 2-D weight."""
    rows, cols = shape
    if group_size is None:
        return scales.reshape(rows, 1).expand(rows, cols)
    groups = cols // group_size
    return scales.reshape(rows, groups, 1).expand(rows, groups, group_size).reshape(shape)


@torch.no_grad()
def uniform_quantize_weight(w: torch.Tensor, bits: int, group_size: int | None = None) -> UniformWeight:
    """Round-to-nearest on a symmetric grid of ``2**bits - 1`` levels, scaled per channel or per group."""
    w = w.detach().to(torch.float32)
    magnitude = w.abs()
    magnitude = magnitude.unflatten(1, (-1, group_size)).amax(-1) if group_size else magnitude.amax(dim=1, keepdim=True)
    limit = 2 ** (bits - 1) - 1
    scales = (magnitude / limit).clamp_min(torch.finfo(torch.float32).tiny)
    codes = (w / _expand_scales(scales, tuple(w.shape), group_size)).round().clamp(-limit, limit)
    return UniformWeight(codes.to(torch.int8 if bits <= 8 else torch.int16), bits, scales, group_size)


@torch.no_grad()
def bake(model: nn.Module, weights: dict) -> None:
    """Write quantized weights into the model's linears, in place.

    The whole model is converted to float32 when its dtype cannot hold the
    quantized values exactly, so what is evaluated is what was quantized.
    """
    dtype = next(parameter.dtype for parameter in model.parameters())
    if not all(q.format is not None and holds_exactly(dtype, q.format) for q in weights.values()):
        model.to(torch.float32)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # the old dtype's cached blocks are dead weight now
    for name, quantized in weights.items():
        parameter = model.get_submodule(name).weight
        if parameter.device.type == "cpu":
            parameter.data = parameter.data.clone()  # a checkpoint's memory-mapped weights are not ours to write into
        parameter.copy_(quantized.values.to(parameter.dtype))


class HessianCollector:
    """Accumulates the Hessian ``2 * XᵀX`` of the inputs of the given linears over forward passes.

    Register it as a context manager around the calibration forward passes
    and read ``hessians[name]`` afterwards.  Each matrix product runs where
    its inputs live; the running sums live on ``store_device`` (the CPU by
    default, since a whole model's Hessians are large).
    """

    def __init__(self, linears: dict[str, nn.Linear], store_device="cpu"):
        self.hessians: dict[str, torch.Tensor] = {}
        self.store_device = torch.device(store_device)
        self._handles = [
            module.register_forward_pre_hook(self._make_hook(name, module.in_features)) for name, module in linears.items()
        ]

    def _make_hook(self, name: str, width: int):
        def hook(module, args):
            x = args[0]
            if not torch.is_tensor(x) or x.dim() < 2:
                return
            x = x.reshape(-1, width).to(torch.float32)
            product = 2.0 * (x.mT @ x)
            if name in self.hessians:
                self.hessians[name].add_(product.to(self.store_device))
            else:
                self.hessians[name] = product.to(self.store_device)
        return hook

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        for handle in self._handles:
            handle.remove()


@torch.no_grad()
def collect_hessians(model, linears, batches, store_device="cpu") -> dict[str, torch.Tensor]:
    """Run every batch in ``batches`` through ``model`` and return each linear's input Hessian."""
    model.eval()
    with HessianCollector(linears, store_device) as collector:
        for input_ids in batches:
            model(input_ids=input_ids.to(next(model.parameters()).device), use_cache=False)
    return collector.hessians


@torch.no_grad()
def gptq(weights: torch.Tensor, hessians: torch.Tensor, quantize_column, blocksize: int = 128, damping: float = 0.01):
    """GPTQ for a stack of ``weights`` of shape ``(batch, rows, cols)`` and their Hessians ``(batch, cols, cols)``.

    ``quantize_column(index, candidates)`` rounds the adjusted column
    ``index`` of every weight, ``candidates`` of shape ``(batch, rows)``, and
    returns the quantized columns.  Returns the quantized weights.
    """
    if weights.dim() != 3 or hessians.shape != (*weights.shape[:1], weights.shape[2], weights.shape[2]):
        raise ValueError(f"expected weights (batch, rows, cols) and Hessians (batch, cols, cols), got {tuple(weights.shape)} and {tuple(hessians.shape)}")
    W = weights.detach().to(torch.float32)
    if W.data_ptr() == weights.data_ptr():  # already float32: round our own copy, not the caller's
        W = W.clone()
    H = hessians.detach().to(W.device, torch.float32)
    if H.data_ptr() == hessians.data_ptr():
        H = H.clone()
    cols = W.shape[2]
    dead = torch.diagonal(H, 0, 1, 2) == 0  # inputs that never fired carry no information
    H += torch.diag_embed(dead.to(H.dtype))
    W.masked_fill_(dead.unsqueeze(1), 0.0)
    average = torch.diagonal(H, 0, 1, 2).mean(-1)
    H += torch.eye(cols, device=W.device) * (damping * average).view(-1, 1, 1)
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(H))
    Hinv = torch.linalg.cholesky(inverse, upper=True)
    del inverse, H

    Q = torch.zeros_like(W)
    for start in range(0, cols, blocksize):
        stop = min(start + blocksize, cols)
        block = W[:, :, start:stop].clone()
        quantized_block = torch.zeros_like(block)
        errors = torch.zeros_like(block)
        block_inverse = Hinv[:, start:stop, start:stop]
        for offset in range(stop - start):
            column = block[:, :, offset]
            q = quantize_column(start + offset, column)
            quantized_block[:, :, offset] = q
            error = (column - q) / block_inverse[:, offset, offset].unsqueeze(1)
            block[:, :, offset:] -= error.unsqueeze(2) * block_inverse[:, offset, offset:].unsqueeze(1)
            errors[:, :, offset] = error
        W[:, :, start:stop] = block
        Q[:, :, start:stop] = quantized_block
        W[:, :, stop:] -= torch.bmm(errors, Hinv[:, start:stop, stop:])
    return Q


@torch.no_grad()
def gptq_weights(weights, hessians, fmt: PositFormat, group_size: int | None, **options) -> list[QuantizedWeight]:
    """GPTQ with a posit quantizer for same-shaped ``weights`` and their ``hessians``, in matching order.

    The scales are fixed from the original weights, as GPTQ assumes, and the
    returned weights keep those scales: what GPTQ chose is what gets stored.
    """
    shape = tuple(weights[0].shape)
    scales = [quantize_weight_tensor(w, fmt, group_size).exponents for w in weights]
    exponents = torch.stack(scales)  # (batch, rows, 1) per channel, (batch, rows, groups) per group

    def quantize_column(index, candidates):
        exponent = exponents[:, :, index // group_size] if group_size else exponents.reshape(exponents.shape[0], -1)
        exponent = exponent.to(candidates.device)
        codes = clamp_codes_below_one(encode(torch.ldexp(candidates.to(torch.float64), -exponent), fmt), fmt)
        return torch.ldexp(decode(codes, fmt), exponent).to(candidates.dtype)

    quantized = gptq(torch.stack([w.detach() for w in weights]), torch.stack(list(hessians)), quantize_column, **options)
    codes = [
        # one weight at a time: the whole stack in float64 would not fit next to the model
        clamp_codes_below_one(encode(torch.ldexp(w.to(torch.float64), -expand_exponents(s.to(w.device), shape)), fmt), fmt)
        for w, s in zip(quantized, scales)
    ]
    return [QuantizedWeight(codes[b], scales[b], fmt, group_size) for b in range(len(weights))]


@torch.no_grad()
def quantize_linears(
    model,
    fmt: PositFormat | None,
    *,
    bits: int | None = None,
    group_size: int | None = 128,
    method: str = "rtn",
    hessians: dict[str, torch.Tensor] | None = None,
    skip: tuple[str, ...] = ("lm_head",),
    device=None,
    batch_bytes: int = 2 << 30,
    **gptq_options,
) -> dict:
    """Quantize every target linear of ``model``; maps its name to the quantized weight.

    ``method`` is ``"rtn"`` (round-to-nearest) or ``"gptq"`` (needs
    ``hessians`` from :func:`collect_hessians`).  Same-shaped weights are
    processed together; ``batch_bytes`` bounds the memory of one such batch.
    Rounding runs on ``device`` (the model's by default; pass the GPU when the
    model itself is offloaded to the CPU).  The results hold codes only, on the CPU.
    """
    if (fmt is None) == (bits is None):
        raise ValueError("give exactly one of a posit format or a uniform bit width")
    if method not in ("rtn", "gptq"):
        raise ValueError(f"method must be rtn or gptq, got {method!r}")
    if method == "gptq" and hessians is None:
        raise ValueError("gptq needs calibration Hessians")
    targets = target_linears(model, skip)
    quantized = {}
    by_shape: dict[tuple, list[str]] = {}
    device = torch.device(device) if device is not None else next(model.parameters()).device
    for name, module in targets.items():
        if fmt is None or method == "rtn":
            w = module.weight.detach().to(device)
            quantized[name] = (
                uniform_quantize_weight(w, bits, group_size) if fmt is None else quantize_weight_tensor(w, fmt, group_size)
            ).to("cpu")  # codes only: a whole model of decoded weights would not fit next to the model
        else:
            by_shape.setdefault(tuple(module.weight.shape), []).append(name)
    for shape, names in by_shape.items():
        # group as many of these as fit in batch_bytes: each costs its weight, three
        # cols x cols float32 matrices (Hessian, inverse, Cholesky factor) and block temporaries
        rows, cols = shape
        per_item = 4 * (rows * cols + 3 * cols * cols) + 8 * 4 * rows * gptq_options.get("blocksize", 128)
        per_chunk = max(1, min(len(names), batch_bytes // per_item))
        for begin in range(0, len(names), per_chunk):
            chunk = names[begin : begin + per_chunk]
            weights = [targets[name].weight.detach().to(device) for name in chunk]
            stacked = [hessians[name].to(device) for name in chunk]
            for name, result in zip(chunk, gptq_weights(weights, stacked, fmt, group_size, **gptq_options)):
                quantized[name] = result.to("cpu")
    return {name: quantized[name] for name in targets}  # in module order, whatever shape they were batched in
