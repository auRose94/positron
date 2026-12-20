"""Storing weights as posits: a compact bit-packed file with a JSON header.

Layout::

    b"PSTN" | u16 version | u32 header length | header (JSON) | payload

The header names every tensor and where its bytes sit in the payload::

    [name, shape, [n, es], scale_count, offset, length]   a posit tensor
    [name, shape, dtype, offset, length]                  any other tensor, stored raw

A posit tensor's bytes are its int8 scale exponents (one per group of inputs,
or per output channel) followed by the bit-packed codes, ``n`` bits each, so
a posit8 model takes a quarter of the float32 payload.  Everything else (normalization buffers, activation
scales, tensors that are not quantized) is stored raw in its own dtype.
"""

from __future__ import annotations

import json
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


def pack_bits(codes: torch.Tensor, nbits: int) -> bytes:
    """Pack integer codes into bytes, ``nbits`` per code, most significant bit first."""
    flat = codes.detach().cpu().reshape(-1).to(torch.int64)
    padding = (-(flat.numel() * nbits)) % 8  # pad the bit stream to a whole byte
    bits = (flat[:, None] >> torch.arange(nbits - 1, -1, -1)) & 1  # (count, nbits), MSB first
    bits = torch.cat([bits.reshape(-1), torch.zeros(padding, dtype=torch.int64)])
    return bytes((bits.reshape(-1, 8) * _BYTE_WEIGHTS).sum(dim=1).to(torch.uint8).tolist())


def unpack_bits(data: bytes, count: int, nbits: int) -> torch.Tensor:
    """Inverse of :func:`pack_bits`; returns ``count`` int64 codes."""
    if count == 0:
        return torch.empty(0, dtype=torch.int64)
    raw = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(torch.int64)
    bits = ((raw[:, None] >> torch.arange(7, -1, -1)) & 1).reshape(-1)[: count * nbits]
    return bits.reshape(count, nbits) @ (1 << torch.arange(nbits - 1, -1, -1))


def _numel(shape) -> int:
    out = 1
    for dim in shape:
        out *= dim
    return out


def _raw_bytes(tensor: torch.Tensor) -> bytes:
    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype == torch.bool:
        tensor = tensor.to(torch.uint8)
    return bytes(tensor.reshape(-1).view(torch.uint8).tolist())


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


def collect(model: nn.Module, quantized: dict | None = None) -> tuple[list[list], bytes]:
    """Serialize ``model.state_dict()`` into header records and a payload.

    ``quantized`` maps tensor names to ``(format, codes, scale_exponents)``;
    by default the posit layers of ``model`` supply their own.
    """
    quantized = quantized_tensors(model) if quantized is None else quantized
    payload = bytearray()
    records = []
    for name, tensor in model.state_dict().items():
        offset = len(payload)
        if name in quantized:
            fmt, codes, exp = quantized[name]
            scales = exp.reshape(-1).to(torch.int8).tolist()
            payload += struct.pack(f"<{len(scales)}b", *scales)
            payload += pack_bits(codes, fmt.n)
            records.append([name, list(tensor.shape), [fmt.n, fmt.es], len(scales), offset, len(payload) - offset])
        else:
            tensor = tensor.detach().cpu().contiguous()
            payload += _raw_bytes(tensor)
            records.append([name, list(tensor.shape), _NAMES[tensor.dtype], offset, len(payload) - offset])
    return records, bytes(payload)


def is_posit(record: list) -> bool:
    """A record is a posit tensor when its third field is ``[n, es]`` rather than a dtype name."""
    return isinstance(record[2], list)


def _header_blob(records: list[dict], arch: dict, meta: dict) -> bytes:
    return json.dumps({"arch": arch, "tensors": records, "meta": meta}, separators=(",", ":")).encode()


def header_size(records: list[dict], arch: dict, meta: dict) -> int:
    """Header size in bytes of the weight file these records would form, magic and prefix included."""
    return len(MAGIC) + _HEADER.size + len(_header_blob(records, arch, meta))


def measure(model: nn.Module, meta: dict | None = None) -> tuple[int, int]:
    """``(header_bytes, payload_bytes)`` of the weight file this model would produce."""
    records, payload = collect(model)
    return header_size(records, model_spec(model), meta or {}), len(payload)


def save(
    model: nn.Module, path, meta: dict | None = None, *, quantized: dict | None = None, arch: dict | None = None
) -> int:
    """Write the model's weights as a posit file.  Returns the number of bytes written.

    ``quantized`` overrides which tensors are stored as posits (see
    :func:`collect`) and ``arch`` the architecture description in the header.
    """
    records, payload = collect(model, quantized)
    blob = _header_blob(records, arch or model_spec(model), meta or {})
    data = MAGIC + _HEADER.pack(VERSION, len(blob)) + blob + payload
    Path(path).write_bytes(data)
    return len(data)


def read(path) -> tuple[dict, bytes]:
    """Parse a posit file into its header and payload."""
    data = Path(path).read_bytes()
    if data[: len(MAGIC)] != MAGIC:
        raise ValueError(f"{path} is not a positron weight file")
    version, length = _HEADER.unpack_from(data, len(MAGIC))
    if version != VERSION:
        raise ValueError(f"unsupported weight file version {version}")
    start = len(MAGIC) + _HEADER.size
    header = json.loads(data[start : start + length])
    return header, data[start + length :]


def header_bytes(path) -> int:
    """Size of a weight file's header, magic and length prefix included.  Reads only the prefix."""
    with open(path, "rb") as file:
        prefix = file.read(len(MAGIC) + _HEADER.size)
    if prefix[: len(MAGIC)] != MAGIC:
        raise ValueError(f"{path} is not a positron weight file")
    return len(MAGIC) + _HEADER.size + _HEADER.unpack_from(prefix, len(MAGIC))[1]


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
    """Copy a posit file's weights into ``model`` (in place).

    Posit tensors come back as their decoded values, so the model ends up
    using exactly the weights the posit model used.  A plain float model
    reproduces a posit model that quantizes weights only; one that also
    quantizes activations rounds between layers, which a float model does
    not.  With ``strict`` every parameter and buffer of the model must be
    filled; stored tensors the model does not have (a plain model has no
    activation scales) are always ignored.
    """
    header, payload = read(path)
    targets = dict(model.state_dict())
    state = {}
    for record in header["tensors"]:
        if record[0] not in targets:
            continue
        tensor = restore(record, tensor_bytes(record, payload))
        state[record[0]] = tensor.to(targets[record[0]].dtype)
    missing, _ = model.load_state_dict(state, strict=False)
    if strict and missing:
        raise RuntimeError(f"the weight file does not contain: {', '.join(missing)}")
    return model
