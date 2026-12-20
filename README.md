# positron

Neural networks whose weights are **stored and computed with posits**, for PyTorch.

Posits (Gustafson's Type III unums, standardized in 2022) are an alternative to
floating point: same bit budget, but precision is spent where networks live. A
posit8 holds the range `2^±24` *and* gives values near 1 the same significant
bits as an `E4M3` float8, so an 8-bit posit network is a quarter of the float32
size without the usual loss.

`positron` gives you the format as pure functions, drop-in `nn.Linear` and
`nn.Conv2d` layers, a bit-packed weight file, and a report on what you stored.

```text
MNIST, MLP 128-64, quantization-aware fine-tuning with posit8 weights and activations

1. float32                          test accuracy 0.9652
2. converted to posit8, no tuning   test accuracy 0.9642
3. fine-tuned as posit8             test accuracy 0.9729

110,112 bytes stored, 3.97x fewer than the float32 weights
```

## Install

```bash
pip install -e .            # needs torch >= 2.0; add [test] for pytest
python -m positron demo     # train float32 vs posit16 vs posit8, print a weight report
```

## The format

```python
import torch, positron as pt

posit8 = pt.posit8                      # PositFormat(8, es=2), the standard's posit8
codes = pt.encode(torch.tensor([0.1, -3.25, 1e-9]), posit8)   # uint8, one byte each
values = pt.decode(codes, posit8)       # the nearest posits, exactly
```

* Any `posit<n, es>` with `2 <= n <= 32` and `0 <= es <= 3`. The standard fixes
  `es = 2`; smaller `es` trades range for fraction bits near 1.
* Rounding is to nearest, ties to even. `overflow="saturate"` (the default),
  `"nar"` or `"raise"` decides what happens beyond `maxpos`.
* Everything is a pure function over tensors and runs on CPU or CUDA.
* Values of up to 32 bits are exact in float64, so the encoder rounds through
  float64 with no second rounding.

`positron.reference` is a second, deliberately slow implementation in exact
rational arithmetic, and `positron.quire` the exact fused dot product:

```python
pt.quire_dot(a_codes, b_codes, posit8, exact=True)   # round(sum(a_i * b_i)) once, exactly
```

## Posit layers

The layers keep their float parameters as the master copy the optimizer sees.
`forward` rounds weights and activations to posits, accumulates, and rounds the
output once, which is what a posit accelerator with a quire computes.

```python
import torch.nn as nn, positron as pt

config = pt.PositConfig(weight=pt.posit8, activation=pt.posit8)
model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
model = pt.quantize_model(model, config)   # in place; the float weights carry over

# ...fine-tune with any optimizer, then:
pt.save(model, "net.pnn")
print(pt.describe_file("net.pnn").to_table())
restored = pt.load(model, "net.pnn")       # or load it into a plain float model
```

`PositLinear` and `PositConv2d` subclass their torch counterparts with the same
parameter names, so a float checkpoint loads straight in:

```python
layer = pt.PositLinear(784, 128, config=config)
layer.load_state_dict(torch.load("float_checkpoint.pt"))
```

`PositConfig` settings:

| setting | meaning |
| --- | --- |
| `weight` | posit format of the weights |
| `activation` | posit format of the layer's inputs and outputs; `None` leaves them in float |
| `gradient` | posit format of the gradients flowing back (straight-through either way) |
| `per_channel` | one power-of-two weight scale per output channel instead of per tensor |
| `quantize_bias` | store the bias as posits too |
| `overflow` | `saturate`, `nar` or `raise` |
| `accumulator` | `float64` (matches the quire) or `float32` (faster, very slightly off) |

Each output channel's weights are divided by a power of two before rounding, so
they sit where posits keep the most fraction bits. To size a layer's *activation*
scale from data, run a batch through it inside `pt.calibrating(model)`.

## Weight files

```text
b"PSTN" | u16 version | u32 header length | header (JSON) | payload

header, one record per tensor:
  [name, shape, [n, es], scale_count, offset, length]   a posit tensor
  [name, shape, dtype, offset, length]                  any other tensor, stored raw
```

A posit tensor is one `int8` scale exponent per output channel followed by the
bit-packed codes, `n` bits each. Everything that is not quantized (normalization
buffers, activation scales) is stored raw, so the file is a complete model.
`positron inspect net.pnn` prints the report without any model code.

The report's columns: bits per value and stored bytes versus float32, value
range and spread, `H` (Shannon entropy of the codes in bits per value, which is
how much a lossless codec could still squeeze out), `SNR dB` of the stored
weights against the float master weights (live models only), and the regime mix,
i.e. which posit regimes the values landed in.

## Results

| task | weights | accuracy | size vs float32 |
| --- | --- | --- | --- |
| two moons, MLP 128-64 | float32 | 0.967 | 100% |
| | posit16 | 0.968 | 51.8% |
| | posit8 | 0.967 | 27.1% |
| MNIST, MLP 128-64 | float32 (2 epochs) | 0.965 | 100% |
| | posit8, fine-tuned | 0.973 | 25.2% |

Two moons through 40 epochs of quantization-aware training; MNIST from
`examples/mnist_qat.py`.

## Command line

```bash
python -m positron demo                                   # the comparison above
python -m positron train --data mnist --weight-format posit16_es1 --out net.pnn
python -m positron inspect net.pnn [--json]
```

## What is exact and what is not

* Encoding and decoding are exact: `decode` of every code of every format with
  up to 12 bits is checked against the rational reference, and the encoder
  against an exact rounder, in the test suite.
* A layer's output is `round(accumulated sum)`. The accumulator is float64; it
  agrees with the exact quire for all but astronomically rare inputs (the tests
  include one where it does not). `accumulator="float32"` is very slightly off.
* A weight that would round up to exactly its channel's scale is pinned to the
  largest posit below it. This costs at most one step on one weight per channel
  and keeps the scale a fixed point, so saving and reloading a layer is a no-op.
* Master weights must hold posit values exactly for that to work: float32 is
  fine up to `n - 2 - es <= 24` significant bits; use float64 parameters beyond
  (the layers warn).

## Limitations

* This is software emulation for research. It is not a fast posit runtime.
* `nn.Linear` and `nn.Conv2d` are quantized; batch norm and other layers are
  stored as they are, not folded.
* The tests are CPU-first; GPU parity is tested when CUDA is available.

## Development

```bash
pytest
```

If a third-party pytest plugin on your machine is broken, disable it with
`pytest -p no:<plugin>`.

## License

Apache-2.0.  See [LICENSE](LICENSE).

## References

* Posit Working Group, *Standard for Posit Arithmetic (2022)*.
* Gustafson & Yonemoto, *Beating Floating Point at its Own Game: Posit Arithmetic* (2017).
* [Unum (number format), Wikipedia](https://en.wikipedia.org/wiki/Unum_(number_format)).
