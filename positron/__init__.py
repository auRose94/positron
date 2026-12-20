"""positron: neural networks whose weights are stored and computed with posits.

Quick tour::

    import torch, positron

    posit8 = positron.PositFormat(8, 2)            # or positron.posit8
    codes = positron.encode(torch.tensor([0.1, -3.25, 1e-9]), posit8)   # -> uint8 codes
    values = positron.decode(codes, posit8)        # nearest posits, exactly

    layer = positron.PositLinear(784, 128, config=positron.PositConfig(weight=posit8))
    model = positron.quantize_model(my_float_model, config)   # or convert one you already have
    positron.save(model, "weights.pnn")           # bit-packed: 1 byte per posit8 weight
    print(positron.describe_file("weights.pnn").to_table())
"""

from . import data, reference
from .format import (
    PositFormat,
    parse_format,
    posit16,
    posit16_es1,
    posit32,
    posit4_es0,
    posit8,
    posit8_es0,
    posit8_es1,
)
from .nn import (
    FLOAT,
    MLP,
    PositConfig,
    PositConv2d,
    PositLinear,
    TensorInfo,
    WeightReport,
    accuracy,
    build_model,
    calibrate,
    calibrating,
    describe_codes,
    describe_file,
    describe_model,
    fit,
    header_bytes,
    is_posit,
    iter_posit_layers,
    load,
    measure,
    model_spec,
    pack_bits,
    predict,
    quantize_model,
    read,
    save,
    unpack_bits,
)
from .posit import decode, decode_parts, encode, regime
from .quire import quire_capacity, quire_dot, quire_matmul, round_fraction

__version__ = "0.1.0"

__all__ = [
    "FLOAT",
    "MLP",
    "PositConfig",
    "PositConv2d",
    "PositFormat",
    "PositLinear",
    "TensorInfo",
    "WeightReport",
    "__version__",
    "accuracy",
    "build_model",
    "calibrate",
    "calibrating",
    "data",
    "decode",
    "decode_parts",
    "describe_codes",
    "describe_file",
    "describe_model",
    "encode",
    "fit",
    "header_bytes",
    "is_posit",
    "iter_posit_layers",
    "load",
    "measure",
    "model_spec",
    "pack_bits",
    "parse_format",
    "posit16",
    "posit16_es1",
    "posit32",
    "posit4_es0",
    "posit8",
    "posit8_es0",
    "posit8_es1",
    "predict",
    "quantize_model",
    "quire_capacity",
    "quire_dot",
    "quire_matmul",
    "read",
    "reference",
    "regime",
    "round_fraction",
    "save",
    "unpack_bits",
]
