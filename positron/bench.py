"""What does posit quantization cost a pretrained language model?

One run loads a model, measures it as it is, then for each configuration
quantizes its linears, measures again, and restores the original weights.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import inspect
import json
import os
from pathlib import Path
import re

import torch

from .evaluate import arc_easy, calibration_batches, perplexity, wikitext2
from .format import PositFormat, parse_format
from .llm import bake, collect_hessians, quantize_linears, target_linears
from .nn.export import WeightFile, is_posit, save, stored_codes
from .nn.frozen import freeze_from_stored, set_submodule
from .nn.quantize import holds_exactly
from .offload import available_memory_floor


@dataclass
class QuantConfig:
    format: PositFormat | None  # None with ``bits``: the uniform integer baseline
    bits: int | None = None
    group_size: int | None = 128
    method: str = "rtn"  # "rtn" or "gptq"

    def __str__(self) -> str:
        number = self.format.name if self.format is not None else f"int{self.bits}"
        scope = f"g{self.group_size}" if self.group_size else "per-channel"
        return f"{number} {scope} {self.method}"


def default_configs() -> list[QuantConfig]:
    """A spread worth comparing: width, exponent bits, scale granularity and the integer baseline."""
    return [
        QuantConfig(PositFormat(8, 1), group_size=None),
        QuantConfig(PositFormat(8, 1)),
        QuantConfig(PositFormat(8, 2)),
        QuantConfig(PositFormat(8, 0)),
        QuantConfig(PositFormat(16, 2)),
        QuantConfig(None, bits=8),
    ]


def parse_configs(formats: str, bits: str, group_sizes: str, methods: str) -> list[QuantConfig]:
    """Configurations from comma-separated lists: every group size, of every format or bit width, by every method.

    A posit list entry is anything :func:`positron.parse_format` reads, a group size of ``0``
    means one scale per output channel, and an empty list is skipped.
    """
    posits = [(parse_format(label), None) for label in formats.split(",") if label]
    widths = [(None, int(width)) for width in bits.split(",") if width]
    groups = [int(size) or None for size in group_sizes.split(",")]
    return [
        QuantConfig(fmt, bits=width, group_size=size, method=method)
        for size in groups
        for fmt, width in posits + widths
        for method in methods.split(",")
    ]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


class OriginalWeights:
    """The original linears of a model, kept for restoring between configurations.

    Weights that a ``safetensors`` checkpoint has are read back from its files,
    which costs no memory.  For the rest, ``scratch_dir`` has them written to
    disk, one file each; without it they are copied in memory.  A linear put aside whole (by
    ``freeze_from_stored(..., aside=originals.aside)``) comes back with its
    weights untouched, whatever happened to the model meanwhile.
    """

    def __init__(self, model, names, checkpoint=None, scratch_dir=None):
        self.copies: dict[str, torch.Tensor] = {}
        self.scratch: dict[str, Path] = {}  # name -> the file holding its weight
        self.files: dict[str, tuple[Path, str]] = {}
        self.aside: dict[str, torch.nn.Module] = {}
        for name in names:
            location = _locate(checkpoint, name + ".weight") if checkpoint else None
            if location is not None:
                self.files[name] = location
            elif scratch_dir is None:
                self.copies[name] = model.get_submodule(name).weight.detach().to("cpu", copy=True)
            else:
                Path(scratch_dir).mkdir(parents=True, exist_ok=True)
                path = Path(scratch_dir) / f"{os.getpid()}-{name.replace('.', '_')}.pt"
                torch.save(model.get_submodule(name).weight.detach().cpu(), path)
                self.scratch[name] = path

    @torch.no_grad()
    def restore(self, model) -> None:
        for name, module in self.aside.items():
            set_submodule(model, name, module)
        self.aside.clear()
        for name, tensor in self.copies.items():
            parameter = model.get_submodule(name).weight
            parameter.copy_(tensor.to(parameter.device, parameter.dtype))
        for name, path in self.scratch.items():
            parameter = model.get_submodule(name).weight
            parameter.copy_(torch.load(path, map_location="cpu").to(parameter.device, parameter.dtype))
        if not self.files:
            return
        from safetensors import safe_open

        handles = {}
        for name, (path, key) in self.files.items():
            if path not in handles:
                handles[path] = safe_open(path, framework="pt", device="cpu")
            parameter = model.get_submodule(name).weight
            parameter.copy_(handles[path].get_tensor(key).to(parameter.device, parameter.dtype))

    def release(self) -> None:
        """Throw away the scratch files, if there are any."""
        for path in self.scratch.values():
            path.unlink(missing_ok=True)
        self.scratch.clear()


def _locate(checkpoint, key: str) -> tuple[Path, str] | None:
    """Where a checkpoint directory keeps ``key``: a shard of an index, a single file, or nowhere."""
    checkpoint = Path(checkpoint)
    index = checkpoint / "model.safetensors.index.json"
    if index.exists():
        shard = json.loads(index.read_text())["weight_map"].get(key)
        return (checkpoint / shard, key) if shard else None
    single = checkpoint / "model.safetensors"
    if single.exists():
        from safetensors import safe_open

        if key in safe_open(single, framework="pt", device="cpu").keys():
            return single, key
    return None


def stored_weights(quantized: dict) -> dict:
    """``quantized`` in the form :func:`positron.save` stores: weight-tensor names to ``(format, codes, exponents)``."""
    return {f"{name}.weight": (weight.format, weight.codes, weight.exponents) for name, weight in quantized.items()}


def stored_layers(quantized: dict) -> dict:
    """``quantized`` in the form :func:`positron.freeze_from_stored` takes: module names to ``(codes, format, exponents)``."""
    return {name: (weight.codes, weight.format, weight.exponents) for name, weight in quantized.items()}


def relative_error(quantized: dict, model, device=None) -> float:
    """Frobenius norm of the weight change over that of the weights, over all quantized tensors.

    ``device`` is where the codes are decoded and compared, the codes' own by
    default.  For a model whose layers sit on the CPU (see
    :func:`positron.layers_on_cpu`) that is float64 work for the processor over
    every weight, minutes for a large model: pass its GPU.
    """
    change = torch.zeros((), dtype=torch.float64)
    before = torch.zeros((), dtype=torch.float64)
    for name, weight in quantized.items():
        original = model.get_submodule(name).weight.detach().to(device, torch.float64)
        change += (weight.to(device).values - original).square().sum().cpu()
        before += original.square().sum().cpu()
    return (change / before).sqrt().item()


def _within_memory_floor(function):
    """Run ``function`` under :func:`positron.available_memory_floor`, from its ``memory_floor`` setting."""
    memory_floor = inspect.signature(function).parameters["memory_floor"].default

    @functools.wraps(function)
    def guarded(*args, **kwargs):
        with available_memory_floor(kwargs.get("memory_floor", memory_floor)):
            return function(*args, **kwargs)

    return guarded


@_within_memory_floor
def benchmark(
    model,
    tokenizer,
    configs: list[QuantConfig],
    *,
    source=None,
    data_dir=None,
    calibration: int = 128,
    seq_len: int = 2048,
    batch_size: int = 2,
    arc_split: str | None = "validation",
    arc_limit: int | None = None,
    arc_batch_size: int = 16,
    eval_chars: int | None = None,
    export_dir=None,
    skip: tuple[str, ...] = ("lm_head",),
    frozen: bool = False,
    scratch_dir=None,
    memory_floor: float = 1.5,
    log=print,
    gptq_options: dict | None = None,
    quantize_device=None,
) -> dict:
    """Measure ``model`` as it is and under each configuration.  The original weights are restored at the end.

    By default the quantized weights are written into the float model (``bake``)
    and the originals restored afterwards: from ``source``, a checkpoint
    directory, which costs no memory; failing that from ``scratch_dir`` on
    disk; failing that from copies in memory.  With ``frozen``, a posit
    configuration the model's dtype holds exactly is measured through
    codes-only layers instead, the float linears put aside untouched: no copy
    of the originals, and half the bytes to stream for a model kept on the CPU.

    ``eval_chars`` truncates the test text for a quick look; the numbers are
    then not comparable to published ones.  ``quantize_device`` is where the
    rounding runs, for a model kept on the CPU (see :func:`positron.layers_on_cpu`).
    ``memory_floor`` (in GB) ends the run if the system's available memory
    drops below it; ``0`` disables that.
    """
    model.eval()
    targets = target_linears(model, skip)
    model_dtype = next(parameter.dtype for parameter in model.parameters())

    def codes_only(config: QuantConfig) -> bool:
        return frozen and config.format is not None and holds_exactly(model_dtype, config.format)

    keep = [] if all(codes_only(config) for config in configs) else list(targets)  # only written-in weights need restoring
    originals = OriginalWeights(model, keep, source, scratch_dir)
    try:
        test_text = wikitext2("test", data_dir)
        if eval_chars:
            test_text = test_text[:eval_chars]

        def measure() -> dict:
            scores = {"perplexity": perplexity(model, tokenizer, test_text, batch_size=batch_size)}
            if arc_split:
                scores.update(arc_easy(model, tokenizer, arc_split, arc_limit, batch_size=arc_batch_size, data_dir=data_dir))
            return scores

        weights = sum(module.weight.numel() for module in targets.values())
        log(f"{len(targets)} linear layers, {weights} weights to quantize")
        report = {"model": None if source is None else str(source), "baseline": measure(), "rows": []}
        log(f"baseline: perplexity {report['baseline']['perplexity']:.4f}")

        hessians = None
        if any(config.method == "gptq" for config in configs):
            if calibration < 1:
                raise ValueError("gptq needs calibration samples")
            batches = calibration_batches(tokenizer, wikitext2("train", data_dir), calibration, seq_len, batch_size)
            log(f"collecting calibration Hessians from {calibration} sequences of {seq_len} tokens")
            hessians = collect_hessians(model, targets, batches)

        original_bytes = sum(module.weight.numel() * module.weight.element_size() for module in targets.values())
        if export_dir is not None:
            Path(export_dir).mkdir(parents=True, exist_ok=True)
        for config in configs:
            quantized = quantize_linears(
                model,
                config.format,
                bits=config.bits,
                group_size=config.group_size,
                method=config.method,
                hessians=hessians,
                skip=skip,
                device=quantize_device,
                **(gptq_options or {}),
            )
            row = {
                "config": str(config),
                "weight_error": relative_error(quantized, model, quantize_device),
                "stored_bytes": sum(weight.stored_bytes for weight in quantized.values()),
            }
            if codes_only(config):
                freeze_from_stored(model, stored_layers(quantized), compute_dtype=model_dtype, aside=originals.aside)
                log(f"{config}: quantized, measuring as codes-only layers")
            else:
                bake(model, quantized)
                log(f"{config}: quantized, measuring")
            row.update(measure())
            originals.restore(model)
            model.to(model_dtype)
            if export_dir is not None and config.format is not None:  # the float linears are back, so the file can name them
                path = Path(export_dir) / f"{_slug(str(config))}.pnn"
                row["file_bytes"] = save(
                    model,
                    path,
                    {"configuration": str(config), "source": str(source), "perplexity": row["perplexity"]},
                    quantized=stored_weights(quantized),
                    arch={"type": "huggingface", "class": type(model).__name__, "source": str(source)},
                )
                row["file"] = str(path)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            row["size_vs_original"] = row["stored_bytes"] / original_bytes
            report["rows"].append(row)
            log(_row(row))
            del quantized  # before the next configuration is quantized: two sets of codes never sit in memory together
        return report
    finally:
        originals.release()


class _FileLayers:
    """The layers a weight file holds codes for, each read from the file when asked for by name.

    What :func:`positron.freeze_from_stored` takes as ``stored``, without
    holding every tensor's codes at once: read back they are int64, several
    times the size of the file.
    """

    def __init__(self, weight_file: WeightFile) -> None:
        self.weight_file = weight_file
        self.records = {
            record[0][: -len(".weight")]: record
            for record in weight_file.header["tensors"]
            if is_posit(record) and len(record[1]) == 2
        }

    def __bool__(self) -> bool:
        return bool(self.records)

    def __contains__(self, name: str) -> bool:
        return name in self.records

    def __getitem__(self, name: str):
        record = self.records[name]
        return stored_codes(record, self.weight_file.blob(record))


def freeze_from_file(model, path, compute_dtype=None) -> int:
    """Replace ``model``'s linears by codes-only posit layers holding exactly what a weight file stores.

    Returns the stored bytes.  ``model`` must be the model the file was made
    from.  The file is read one tensor at a time, each dropped once its layer
    is built.
    """
    stored = _FileLayers(WeightFile(path))
    if not stored:
        raise ValueError(f"{path} holds no posit weights")
    return freeze_from_stored(model, stored, compute_dtype)


def format_report(report: dict) -> str:
    header = f"{'configuration':<26}{'perplexity':>11}{'ARC acc':>9}{'acc norm':>10}{'weight err':>11}{'size':>7}"
    lines = [header, "-" * len(header), _row(report["baseline"], "baseline")]
    lines += [_row(row) for row in report["rows"]]
    return "\n".join(lines)


def _row(scores: dict, label: str | None = None) -> str:
    """One line for a measurement; extra keys of a benchmark row are shown when present."""
    line = f"{label or scores['config']:<26}{scores['perplexity']:>11.4f}"
    if "acc" in scores:
        line += f"{scores['acc']:>9.4f}{scores['acc_norm']:>10.4f}"
    if "weight_error" in scores:
        line += f"{scores['weight_error']:>11.4f}{scores['size_vs_original']:>7.3f}"
    return line.rstrip(".")


__all__ = [
    "OriginalWeights",
    "QuantConfig",
    "benchmark",
    "default_configs",
    "format_report",
    "freeze_from_file",
    "parse_configs",
    "relative_error",
    "stored_layers",
    "stored_weights",
]
