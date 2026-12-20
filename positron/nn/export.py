"""Storing weights as posits: a compact bit-packed file with a JSON header.

Layout::

    b"PSTN" | u16 version | u32 header length | header (JSON) | payload

The header names every tensor and where its bytes sit in the payload::

    [name, shape, [n, es], scale_count, offset, length]   a posit tensor
    [name, shape, dtype, offset, length]                  any other tensor, stored raw

A posit tensor's bytes are its int8 scale exponents (one per group of inputs,
or per output channel) followed by the bit-packed codes, ``n`` bits each, so
a posit8 model takes a quarter of the float32 payload.  Everything else
(normalization buffers, activation scales, tensors that are not quantized) is
stored raw in its own dtype.

Tensors are written and read one at a time, in chunks, so neither a model's
file nor any one tensor needs a second copy of itself in memory.
"""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path

import torch
from torch import nn

from ..format import PositFormat
from ..posit import decode
from .convert import iter_posit_layers
from .mlp import model_spec
from .quantize import expand_exponents

MAGIC = b"PSTN"
VERSION = 1
_HEADER = struct.Struct("<HI")  # version, header length
_CHUNK_TARGET = 1 << 20  # codes per chunk when packing, bytes when unpacking

_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
}
_NAMES = {v: k for k, v in _DTYPES.items()}
_BYTE_WEIGHTS = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.int64)


def _as_bytes(uint8: torch.Tensor) -> bytes:
    try:
        return uint8.numpy().tobytes()
    except (RuntimeError, TypeError):  # no numpy around: one Python int per byte is fine for small tensors
        return bytes(uint8.tolist())


def _packed_chunks(flat: torch.Tensor, nbits: int):
    """``flat`` bit-packed in chunks; joined they are :func:`pack_bits`' output."""
    if nbits == 8:
        yield _as_bytes(flat.to(torch.uint8))  # the code is its own byte
        return
    group = 8 // math.gcd(8, nbits)  # codes that fill a whole number of bytes
    step = group * max(1, _CHUNK_TARGET // group)  # so every chunk but the last is a whole number of bytes
    shifts = torch.arange(nbits - 1, -1, -1)
    for begin in range(0, flat.numel(), step):
        bits = ((flat[begin : begin + step, None] >> shifts) & 1).reshape(-1)
        padding = (-bits.numel()) % 8  # only the last chunk can need it
        if padding:
            bits = torch.cat([bits, torch.zeros(padding, dtype=torch.int64)])
        yield bytes((bits.reshape(-1, 8) * _BYTE_WEIGHTS).sum(dim=1).to(torch.uint8).tolist())


def pack_bits(codes: torch.Tensor, nbits: int) -> bytes:
    """Pack integer codes into bytes, ``nbits`` per code, most significant bit first, zero padded to a byte."""
    return b"".join(_packed_chunks(codes.detach().cpu().reshape(-1).to(torch.int64), nbits))


def unpack_bits(data: bytes, count: int, nbits: int) -> torch.Tensor:
    """Inverse of :func:`pack_bits`; returns ``count`` int64 codes."""
    if count == 0:
        return torch.empty(0, dtype=torch.int64)
    if nbits == 8:
        return torch.frombuffer(bytearray(data[:count]), dtype=torch.uint8).to(torch.int64)
    group_bytes = nbits * (8 // math.gcd(8, nbits)) // 8  # bytes holding a whole number of codes
    step = group_bytes * max(1, _CHUNK_TARGET // group_bytes)
    raw = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    weights = 1 << torch.arange(nbits - 1, -1, -1)
    shifts = torch.arange(7, -1, -1)
    out = torch.empty(count, dtype=torch.int64)
    done = 0
    for begin in range(0, raw.numel(), step):
        chunk = raw[begin : begin + step].to(torch.int64)
        take = min(chunk.numel() * 8 // nbits, count - done)
        bits = ((chunk[:, None] >> shifts) & 1).reshape(-1)[: take * nbits]
        out[done : done + take] = bits.reshape(take, nbits) @ weights
        done += take
    return out


def _numel(shape) -> int:
    out = 1
    for dim in shape:
        out *= dim
    return out


def _raw_bytes(tensor: torch.Tensor) -> bytes:
    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype == torch.bool:
        tensor = tensor.to(torch.uint8)
    return _as_bytes(tensor.reshape(-1).view(torch.uint8))


def quantized_tensors(model: nn.Module) -> dict[str, tuple[PositFormat, torch.Tensor, torch.Tensor]]:
    """Map each posit-quantized tensor name to ``(format, codes, scale_exponents)``.

    The codes come from the layers themselves, so a file holds exactly the
    weights the layers multiply by in ``forward``.
    """
    out = {}
    for name, layer in iter_posit_layers(model):
        prefix = f"{name}." if name else ""  # the model itself may be the layer
        out[f"{prefix}weight"] = (layer.posit.weight, layer.weight_codes(), layer.weight_exponents())
        if layer.bias is not None and layer.posit.quantize_bias:
            out[f"{prefix}bias"] = (layer.posit.weight, layer.bias_codes(), layer.bias_exponent())
    return out


def _entries(model: nn.Module, quantized: dict | None):
    """``(name, tensor, entry)`` for every tensor of ``model.state_dict()``; ``entry`` is None for a raw tensor."""
    quantized = quantized_tensors(model) if quantized is None else quantized
    for name, tensor in model.state_dict().items():
        yield name, tensor, quantized.get(name)


def _length(tensor: torch.Tensor, entry) -> int:
    """Bytes a tensor takes in the payload, known before anything is serialized."""
    if entry is None:
        return tensor.numel() * (1 if tensor.dtype == torch.bool else tensor.element_size())
    fmt, codes, exponents = entry
    return exponents.numel() + (codes.numel() * fmt.n + 7) // 8


def _record(name: str, tensor: torch.Tensor, entry, offset: int) -> list:
    shape = list(tensor.shape)
    if entry is None:
        dtype = torch.uint8 if tensor.dtype == torch.bool else tensor.dtype
        return [name, shape, _NAMES[dtype], offset, _length(tensor, entry)]
    fmt = entry[0]
    return [name, shape, [fmt.n, fmt.es], entry[2].numel(), offset, _length(tensor, entry)]


def _write_entry(target, tensor: torch.Tensor, entry) -> None:
    """Append one tensor to ``target`` in the file's layout."""
    if entry is None:
        target.write(_raw_bytes(tensor))
        return
    fmt, codes, exponents = entry
    target.write(struct.pack(f"<{exponents.numel()}b", *exponents.reshape(-1).to(torch.int8).tolist()))
    for chunk in _packed_chunks(codes.detach().cpu().reshape(-1).to(torch.int64), fmt.n):
        target.write(chunk)


def collect(model: nn.Module, quantized: dict | None = None) -> tuple[list[list], bytes]:
    """Serialize ``model.state_dict()`` into header records and a payload held in memory.

    ``quantized`` maps tensor names to ``(format, codes, scale_exponents)``;
    by default the posit layers of ``model`` supply their own.  For a model
    whose file would not fit in memory, :func:`save` streams the same layout.
    """
    quantized = quantized_tensors(model) if quantized is None else quantized
    records, payload = [], bytearray()
    for name, tensor, entry in _entries(model, quantized):
        records.append(_record(name, tensor, entry, len(payload)))
        _write_entry(payload, tensor, entry)
    return records, bytes(payload)


def is_posit(record: list) -> bool:
    """A record is a posit tensor when its third field is ``[n, es]`` rather than a dtype name."""
    return isinstance(record[2], list)


def _header_blob(records: list[dict], arch: dict, meta: dict) -> bytes:
    return json.dumps({"arch": arch, "tensors": records, "meta": meta}, separators=(",", ":")).encode()


def header_size(records: list[dict], arch: dict, meta: dict) -> int:
    """Header size in bytes of the weight file these records would form, magic and prefix included."""
    return len(MAGIC) + _HEADER.size + len(_header_blob(records, arch, meta))


def _records_of(entries) -> list[list]:
    """Header records for ``_entries`` output, offsets running over the payload; nothing is serialized."""
    records, offset = [], 0
    for name, tensor, entry in entries:
        records.append(_record(name, tensor, entry, offset))
        offset += records[-1][-1]
    return records


def measure(model: nn.Module, meta: dict | None = None) -> tuple[int, int]:
    """``(header_bytes, payload_bytes)`` of the weight file this model would produce.  Writes nothing."""
    records = _records_of(_entries(model, None))
    return header_size(records, model_spec(model), meta or {}), sum(record[-1] for record in records)


def save(
    model: nn.Module, path, meta: dict | None = None, *, quantized: dict | None = None, arch: dict | None = None
) -> int:
    """Write the model's weights as a posit file, one tensor at a time.  Returns the number of bytes written.

    ``quantized`` overrides which tensors are stored as posits (see
    :func:`collect`) and ``arch`` the architecture description in the header.
    The file is written under a temporary name and renamed when complete, so
    an interrupted save leaves no truncated file behind.
    """
    entries = list(_entries(model, quantized))
    records = _records_of(entries)
    blob = _header_blob(records, arch or model_spec(model), meta or {})
    path = Path(path)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "wb") as file:
        file.write(MAGIC)
        file.write(_HEADER.pack(VERSION, len(blob)))
        file.write(blob)
        for _, tensor, entry in entries:
            _write_entry(file, tensor, entry)
    os.replace(partial, path)
    return len(MAGIC) + _HEADER.size + len(blob) + sum(record[-1] for record in records)


class WeightFile:
    """A posit weight file opened for reading: its header up front, each tensor's bytes read on demand.

    Only the header is read when the file is opened, so a file larger than
    memory can be inspected, reported on and loaded tensor by tensor.
    """

    def __init__(self, path) -> None:
        self.path = Path(path)
        with open(self.path, "rb") as file:
            prefix = file.read(len(MAGIC) + _HEADER.size)
            if prefix[: len(MAGIC)] != MAGIC:
                raise ValueError(f"{path} is not a positron weight file")
            version, length = _HEADER.unpack_from(prefix, len(MAGIC))
            if version != VERSION:
                raise ValueError(f"unsupported weight file version {version}")
            self.header = json.loads(file.read(length))
        self.header_bytes = len(MAGIC) + _HEADER.size + length

    def blob(self, record: list) -> bytes:
        """The stored bytes of one tensor."""
        with open(self.path, "rb") as file:
            file.seek(self.header_bytes + record[-2])
            return file.read(record[-1])

    def payload(self) -> bytes:
        """The whole payload, header excluded."""
        with open(self.path, "rb") as file:
            file.seek(self.header_bytes)
            return file.read()


def read(path) -> tuple[dict, bytes]:
    """Parse a posit file into its header and payload.  For one too large to hold, use :class:`WeightFile`."""
    weight_file = WeightFile(path)
    return weight_file.header, weight_file.payload()


def header_bytes(path) -> int:
    """Size of a weight file's header, magic and length prefix included.  Reads only the prefix."""
    return WeightFile(path).header_bytes


def tensor_bytes(record: list, payload: bytes) -> bytes:
    return payload[record[-2] : record[-2] + record[-1]]


def stored_codes(record: list, blob: bytes) -> tuple[torch.Tensor, PositFormat, torch.Tensor]:
    """A posit tensor's stored form: ``(codes with the tensor's shape, format, scale exponents)``."""
    fmt = PositFormat(*record[2])
    count = record[3]
    exp = torch.tensor(struct.unpack_from(f"<{count}b", blob), dtype=torch.int64)
    codes = unpack_bits(blob[count:], _numel(record[1]), fmt.n).reshape(tuple(record[1]))
    return codes, fmt, exp


def restore(record: list, blob: bytes) -> torch.Tensor:
    """Rebuild a stored tensor: posit codes are decoded (and unscaled) into float values."""
    shape = tuple(record[1])
    if not is_posit(record):
        return torch.frombuffer(bytearray(blob), dtype=_DTYPES[record[2]]).reshape(shape).clone()
    codes, fmt, exp = stored_codes(record, blob)
    return torch.ldexp(decode(codes, fmt), expand_exponents(exp, shape))


def load(model: nn.Module, path, strict: bool = True) -> nn.Module:
    """Copy a posit file's weights into ``model`` (in place), one tensor at a time.

    Posit tensors come back as their decoded values, so the model ends up
    using exactly the weights the posit model used.  A plain float model
    reproduces a posit model that quantizes weights only; one that also
    quantizes activations rounds between layers, which a float model does
    not.  With ``strict`` every parameter and buffer of the model must be
    filled; stored tensors the model does not have (a plain model has no
    activation scales) are always ignored.
    """
    weight_file = WeightFile(path)
    targets = dict(model.state_dict())
    state = {}
    for record in weight_file.header["tensors"]:
        if record[0] not in targets:
            continue
        tensor = restore(record, weight_file.blob(record))
        state[record[0]] = tensor.to(targets[record[0]].dtype)
    missing, _ = model.load_state_dict(state, strict=False)
    if strict and missing:
        raise RuntimeError(f"the weight file does not contain: {', '.join(missing)}")
    return model
