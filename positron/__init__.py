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

from . import data, evaluate, llm, reference
from .bench import QuantConfig, benchmark, default_configs, format_report, freeze_from_file, stored_layers, stored_weights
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
from .evaluate import (
    arc_easy,
    calibration_batches,
    load_examples,
    loglikelihoods,
    perplexity,
    prepare_data,
    wikitext2,
)
from .llm import HessianCollector, bake, collect_hessians, gptq, gptq_weights, quantize_linears, target_linears
from .nn import (
    FLOAT,
    MLP,
    PositConfig,
    PositConv2d,
    PositLinear,
    PositWeightLinear,
    TensorInfo,
    WeightFile,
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
from .offload import available_memory_floor, decoder_layers, layers_on_cpu
from .posit import decode, decode_parts, encode, regime
from .quire import quire_capacity, quire_dot, quire_matmul, round_fraction

__version__ = "0.1.0"

__all__ = [
    "FLOAT",
    "HessianCollector",
    "MLP",
    "PositConfig",
    "PositConv2d",
    "PositFormat",
    "PositLinear",
    "PositWeightLinear",
    "QuantConfig",
    "TensorInfo",
    "WeightFile",
    "WeightReport",
    "__version__",
    "accuracy",
    "arc_easy",
    "available_memory_floor",
    "bake",
    "benchmark",
    "build_model",
    "calibrate",
    "calibrating",
    "calibration_batches",
    "collect_hessians",
    "data",
    "decode",
    "decode_parts",
    "decoder_layers",
    "default_configs",
    "describe_codes",
    "describe_file",
    "describe_model",
    "encode",
    "evaluate",
    "fit",
    "header_bytes",
    "is_posit",
    "iter_posit_layers",
    "layers_on_cpu",
    "llm",
    "load",
    "load_examples",
    "loglikelihoods",
    "measure",
    "model_spec",
    "pack_bits",
    "parse_format",
    "perplexity",
    "posit16",
    "posit16_es1",
    "posit32",
    "posit4_es0",
    "posit8",
    "posit8_es0",
    "posit8_es1",
    "predict",
    "prepare_data",
    "quantize_linears",
    "quantize_model",
    "quire_capacity",
    "quire_dot",
    "quire_matmul",
    "read",
    "reference",
    "regime",
    "round_fraction",
    "save",
    "stored_layers",
    "stored_weights",
    "target_linears",
    "unpack_bits",
    "wikitext2",
]
