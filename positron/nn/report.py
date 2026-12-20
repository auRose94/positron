"""Weight information: what a model stores, how big it is, and what rounding cost.

A model and its weight file are described in the same terms, from the same
records, so the numbers agree: :func:`describe_model` reports a model as its
file would hold it (and adds the rounding error against the float master
weights the optimizer sees), :func:`describe_file` needs no model code at all.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math

import torch

from ..format import PositFormat
from ..posit import decode, decode_parts
from .export import WeightFile, _entries, _length, _records_of, expand_exponents, header_size, is_posit, restore, stored_codes
from .mlp import model_spec


@dataclass
class TensorInfo:
    name: str
    kind: str  # "posit" or "raw"
    shape: list[int]
    count: int
    bits_per_value: int
    stored_bytes: int  # in the weight file: codes plus the scale exponents
    fp32_bytes: int
    min: float
    max: float
    mean: float
    std: float
    zero_fraction: float
    format: str | None = None  # e.g. "posit8"
    n: int | None = None
    es: int | None = None
    dtype: str | None = None  # raw tensors only
    scale_exp: list[int] = field(default_factory=list)  # one per group of inputs, as stored
    code_entropy_bits: float | None = None  # Shannon entropy of the stored codes
    regime_counts: list[tuple[int, int]] = field(default_factory=list)  # (regime, count)
    max_abs_error: float | None = None  # versus the float master weights
    rmse_error: float | None = None
    snr_db: float | None = None


@dataclass
class WeightReport:
    tensors: list[TensorInfo]
    source: str
    meta: dict = field(default_factory=dict)
    header_bytes: int = 0  # header of the weight file this describes, magic and prefix included

    @property
    def count(self) -> int:
        return sum(t.count for t in self.tensors)

    @property
    def stored_bytes(self) -> int:
        """Bytes of tensor data in the payload, scales included."""
        return sum(t.stored_bytes for t in self.tensors)

    @property
    def fp32_bytes(self) -> int:
        return sum(t.fp32_bytes for t in self.tensors)

    @property
    def file_bytes(self) -> int:
        return self.header_bytes + self.stored_bytes

    @property
    def compression(self) -> float:
        """Size of the same weights as float32 divided by the size of the weight file."""
        return self.fp32_bytes / self.file_bytes if self.file_bytes else 1.0

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "meta": self.meta,
            "count": self.count,
            "stored_bytes": self.stored_bytes,
            "header_bytes": self.header_bytes,
            "file_bytes": self.file_bytes,
            "fp32_bytes": self.fp32_bytes,
            "compression": self.compression,
            "tensors": [_jsonable(asdict(t)) for t in self.tensors],
        }

    def to_table(self) -> str:
        return _format_table(self)

    def summary(self) -> str:
        posit = [t for t in self.tensors if t.kind == "posit"]
        formats = sorted({t.format for t in posit if t.format})
        share = 100.0 * self.file_bytes / self.fp32_bytes if self.fp32_bytes else 0.0
        return (
            f"{self.count} values in {len(self.tensors)} tensors: {self.stored_bytes} bytes of tensor data "
            f"+ {self.header_bytes} bytes of header = {self.file_bytes} bytes "
            f"({self.fp32_bytes} bytes as float32; the file is {share:.1f}% of that)"
            + (f"; {len(posit)} tensors as {', '.join(formats)}" if posit else "")
        )


def _jsonable(value):
    """Strict JSON: an infinite SNR (lossless rounding) becomes the string "inf"."""
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


_STATS_CHUNK = 1 << 22  # values per slice when statistics are gathered


def _stats(values: torch.Tensor) -> dict:
    """Minimum, maximum, mean, standard deviation and zero fraction, gathered slice by slice in float64.

    A language model's embedding table holds a billion values: as one float64
    tensor that is more memory than its file is worth.
    """
    flat = values.detach().reshape(-1)
    count = flat.numel()
    if count == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0, "zero_fraction": 0.0}
    low, high, total, zeros = math.inf, -math.inf, 0.0, 0
    for piece in flat.split(_STATS_CHUNK):
        piece = piece.to(torch.float64)
        low, high = min(low, piece.min().item()), max(high, piece.max().item())
        total += piece.sum().item()
        zeros += int((piece == 0).sum())
    mean = total / count
    deviation = 0.0
    for piece in flat.split(_STATS_CHUNK):
        deviation += (piece.to(torch.float64) - mean).square().sum().item()
    return {
        "min": low,
        "max": high,
        "mean": mean,
        "std": math.sqrt(deviation / (count - 1)) if count > 1 else 0.0,
        "zero_fraction": zeros / count,
    }


def _entropy_bits(codes: torch.Tensor, fmt: PositFormat) -> float:
    counts = torch.bincount(codes.reshape(-1).to(torch.int64), minlength=1 << fmt.n).to(torch.float64)
    p = counts[counts > 0] / codes.numel()
    return -(p * p.log2()).sum().item()


def _regime_counts(codes: torch.Tensor, fmt: PositFormat) -> list[tuple[int, int]]:
    """How many codes sit in each regime (zero and NaR have none)."""
    parts = decode_parts(codes, fmt)
    regimes = parts.regime[parts.mant != 0] + (fmt.n - 2)
    if regimes.numel() == 0:
        return []
    counts = torch.bincount(regimes, minlength=2 * fmt.n - 3)
    return [(i - (fmt.n - 2), c) for i, c in enumerate(counts.tolist()) if c]


def _add_error(info: TensorInfo, master: torch.Tensor, stored: torch.Tensor) -> None:
    reference = master.detach().to(torch.float64).reshape(-1).cpu()
    error = stored.detach().to(torch.float64).reshape(-1).cpu() - reference
    power = reference.square().sum().item()
    noise = error.square().sum().item()
    info.max_abs_error = error.abs().max().item()
    info.rmse_error = error.square().mean().sqrt().item()
    if noise > 0:
        info.snr_db = 10.0 * torch.log10(torch.tensor(power / noise)).item()
    elif power > 0:
        info.snr_db = float("inf")  # rounding was lossless
    else:
        info.snr_db = None


def describe_codes(
    name: str,
    codes: torch.Tensor,
    fmt: PositFormat,
    scale_exp: torch.Tensor,
    master: torch.Tensor | None = None,
    stored_bytes: int | None = None,
) -> TensorInfo:
    """Describe a tensor stored as posit codes under the scale exponents ``scale_exp``.

    ``scale_exp`` is one exponent per group of inputs (or per output
    channel), as stored, and that is what the report lists: one per weight
    would be a list the size of the tensor.  ``stored_bytes`` overrides the
    codes' own size, for a file that also holds the scales.
    """
    exp = expand_exponents(scale_exp, tuple(codes.shape))
    values = torch.ldexp(decode(codes, fmt), exp)
    count = codes.numel()
    info = TensorInfo(
        name=name,
        kind="posit",
        shape=list(codes.shape),
        count=count,
        bits_per_value=fmt.n,
        stored_bytes=stored_bytes if stored_bytes is not None else (count * fmt.n + 7) // 8,
        fp32_bytes=4 * count,
        format=fmt.name,
        n=fmt.n,
        es=fmt.es,
        scale_exp=scale_exp.reshape(-1).tolist(),
        code_entropy_bits=_entropy_bits(codes, fmt),
        regime_counts=_regime_counts(codes, fmt),
        **_stats(values),
    )
    if master is not None:
        _add_error(info, master, values)
    return info


def describe_raw(name: str, tensor: torch.Tensor) -> TensorInfo:
    """Describe a tensor stored in its ordinary dtype."""
    count = tensor.numel()
    return TensorInfo(
        name=name,
        kind="raw",
        shape=list(tensor.shape),
        count=count,
        bits_per_value=tensor.element_size() * 8,
        stored_bytes=count * tensor.element_size(),
        fp32_bytes=4 * count,
        dtype=str(tensor.dtype).removeprefix("torch."),
        **_stats(tensor),
    )


def describe_model(model, include_error: bool = True, meta: dict | None = None) -> WeightReport:
    """Report on a model exactly as its weight file would hold it.

    With ``include_error`` the posit weights are compared with the float
    master weights the optimizer sees, giving the rounding error and SNR.
    """
    tensors = []
    entries = list(_entries(model, None))
    for name, tensor, entry in entries:
        if entry is None:
            tensors.append(describe_raw(name, tensor))
        else:
            fmt, codes, exp = entry
            tensors.append(describe_codes(name, codes, fmt, exp, tensor if include_error else None, _length(tensor, entry)))
    header = header_size(_records_of(entries), model_spec(model), meta or {})
    return WeightReport(tensors, source=type(model).__name__, meta=meta or {}, header_bytes=header)


def describe_file(path) -> WeightReport:
    """Report on a weight file without needing the model's code.  Reads one tensor at a time."""
    weight_file = WeightFile(path)
    tensors = []
    for record in weight_file.header["tensors"]:
        blob = weight_file.blob(record)
        if is_posit(record):
            codes, fmt, exp = stored_codes(record, blob)
            tensors.append(describe_codes(record[0], codes, fmt, exp, stored_bytes=record[-1]))
        else:
            tensors.append(describe_raw(record[0], restore(record, blob)))
    meta = weight_file.header.get("meta", {})
    return WeightReport(tensors, source=str(path), meta=meta, header_bytes=weight_file.header_bytes)


def _regime_mix(counts: list[tuple[int, int]]) -> str:
    total = sum(c for _, c in counts)
    if total == 0:
        return "-"
    return " ".join(f"{r:+d}:{100.0 * c / total:.0f}%" for r, c in counts)


def _fmt_number(value: float) -> str:
    return "-" if value is None else f"{value:.4g}"


def _format_table(report: WeightReport) -> str:
    columns = ("tensor", "format", "shape", "values", "bits", "bytes", "of fp32", "min", "max", "std", "H", "SNR dB", "regime mix")
    rows = []
    for t in report.tensors:
        shape = "(" + ",".join(str(d) for d in t.shape) + ")"
        rows.append(
            (
                t.name,
                t.format or t.dtype or t.kind,
                shape,
                f"{t.count}",
                f"{t.bits_per_value}",
                f"{t.stored_bytes}",
                f"{t.stored_bytes / t.fp32_bytes:.3g}" if t.fp32_bytes else "-",
                _fmt_number(t.min),
                _fmt_number(t.max),
                _fmt_number(t.std),
                "-" if t.code_entropy_bits is None else f"{t.code_entropy_bits:.2f}",
                "-" if t.snr_db is None else ("inf" if t.snr_db == float("inf") else f"{t.snr_db:.1f}"),
                _regime_mix(t.regime_counts) if t.regime_counts else "-",
            )
        )
    widths = [max(len(str(r[i])) for r in (columns, *rows)) for i in range(len(columns))]
    line = "  ".join(str(cell).ljust(w) for cell, w in zip(columns, widths))
    text = [line.rstrip(), "-" * len(line)]
    text += ("  ".join(str(cell).ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows)
    text += ["", report.summary()]
    return "\n".join(text)
