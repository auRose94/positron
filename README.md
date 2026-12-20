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
| `group_size` | narrower still: one weight scale per this many inputs; it must divide the layer's input width |
| `quantize_bias` | store the bias as posits too |
| `overflow` | `saturate`, `nar` or `raise` |
| `accumulator` | `float64` (matches the quire) or `float32` (faster, very slightly off) |

Each output channel's weights (or each group of `group_size` inputs inside a
channel) are divided by a power of two before rounding, so they sit where
posits keep the most fraction bits. Finer scales are not free: a group costs a
byte for its exponent, 0.8% more storage with groups of 128. To size a layer's
*activation* scale from data, run a batch through it inside `pt.calibrating(model)`.

## Weight files

```text
b"PSTN" | u16 version | u32 header length | header (JSON) | payload

header, one record per tensor:
  [name, shape, [n, es], scale_count, offset, length]   a posit tensor
  [name, shape, dtype, offset, length]                  any other tensor, stored raw
```

A posit tensor is its `int8` scale exponents (one per group of inputs, or per
output channel) followed by the bit-packed codes, `n` bits each. Everything
that is not quantized (normalization
buffers, activation scales) is stored raw, so the file is a complete model.
`positron inspect net.pnn` prints the report without any model code.

The report's columns: bits per value and stored bytes versus float32, value
range and spread, `H` (Shannon entropy of the codes in bits per value, which is
how much a lossless codec could still squeeze out), `SNR dB` of the stored
weights against the float master weights (live models only), and the regime mix,
i.e. which posit regimes the values landed in.

Files are written and read one tensor at a time, and `pt.WeightFile(path)`
reads only the header up front, so a file never has to fit in memory next to
its model: `positron inspect` reports on a language model's file the same way.
A save is renamed into place only once it is complete.

## Results

| task | weights | accuracy | size vs float32 |
| --- | --- | --- | --- |
| two moons, MLP 128-64 | float32 | 0.967 | 100% |
| | posit16 | 0.968 | 51.8% |
| | posit8 | 0.967 | 27.1% |
| MNIST, MLP 128-64, 4 epochs | float32 | 0.974 | 100% |
| | posit8, last 2 epochs quantized | 0.972 | 25.2% |
| | posit8_es1, last 2 epochs quantized | 0.973 | 25.2% |
| | posit8_es1, groups of 16 | 0.972 | 26.7% |

Two moons through 40 epochs of quantization-aware training; MNIST from
`examples/mnist_qat.py`, two epochs in float32 then two with posit weights and
activations. Converting after the float epochs costs nothing (0.964 from
0.965), and the posit8 rows differ by less than the noise of 10,000 test
images: on a network this small the choice of exponent bits and scale
granularity does not show. On a language model it does, see below.

## Quantizing a language model

The `nn.Linear` weights of a Hugging Face model can be rounded to posits after
the fact, with no retraining. Weights only: activations keep their float dtype.
Each group of 128 input weights gets a power-of-two scale, stored as an `int8`
exponent and chosen so the group's largest weight lands just under 1.

```python
import positron as pt

quantized = pt.quantize_linears(model, pt.posit8_es1, group_size=128)  # round-to-nearest
pt.bake(model, quantized)                     # write the rounded weights back into the model
pt.save(model, "qwen.pnn", quantized=pt.stored_weights(quantized))
```

GPTQ (Frantar et al., 2023) can do better than rounding each weight on its
own. It rounds a matrix column by column and shifts each column's rounding
error onto the columns after it, chosen to cancel on calibration data. Where
that pays off is in the results below.

```python
linears = pt.target_linears(model)            # every Linear but the output head
text = pt.wikitext2("train")                  # or a directory filled by prepare-data
batches = pt.calibration_batches(tokenizer, text, n_samples=128, seq_len=2048)
hessians = pt.collect_hessians(model, linears, batches)
quantized = pt.quantize_linears(model, pt.posit8_es1, group_size=128, method="gptq", hessians=hessians)
```

To run the result without the float weights, swap the linears for codes-only
layers that decode on the fly: a byte per posit8 weight, computed in
`bfloat16`, which holds every posit8 value exactly (`float32` for posit16).

```python
pt.freeze_from_file(model, "qwen.pnn")        # or pt.freeze_model(model, pt.posit8_es1, 128)
```

Memory stays flat at this scale. A codes-only layer shares the codes it is
given instead of copying them and takes the place of the layer it replaces,
`freeze_from_file` reads a file one tensor at a time, and evaluation scores a
batch and drops its logits before the next one runs: over a vocabulary of a
quarter million tokens those are gigabytes each.

### Results

Qwen2.5-1.5B-Instruct, every linear but the head, round-to-nearest, measured
on one RTX 5060 Ti. Perplexity on the WikiText-2 test set (lower is better);
zero-shot accuracy on ARC-Easy validation, 570 questions, where a difference
under about two points is noise. `int8` is the usual alternative, a uniform
8-bit grid with a float scale per group.

| weights | perplexity | ARC-Easy acc | acc norm | weight error | size vs bf16 |
| --- | --- | --- | --- | --- | --- |
| bf16 | 8.656 | 0.768 | 0.747 | | 100% |
| int8, per channel | 8.661 | 0.763 | 0.742 | 1.00% | 50.0% |
| posit8_es1, per channel | 8.688 | 0.775 | 0.751 | 2.01% | 50.0% |
| int8, groups of 256 | 8.653 | 0.774 | 0.749 | 0.76% | 50.4% |
| posit8_es1, groups of 256 | 8.671 | 0.767 | 0.747 | 1.78% | 50.2% |
| int8, groups of 128 | 8.652 | 0.774 | 0.747 | 0.69% | 50.8% |
| posit8_es1, groups of 128 | 8.668 | 0.770 | 0.753 | 1.74% | 50.4% |
| posit8_es0, groups of 128 | 8.664 | 0.772 | 0.753 | 2.05% | 50.4% |
| posit8, groups of 128 | 8.698 | 0.775 | 0.749 | 2.69% | 50.4% |
| int8, groups of 64 | 8.653 | 0.774 | 0.744 | 0.62% | 51.6% |
| posit8_es1, groups of 64 | 8.665 | 0.765 | 0.742 | 1.69% | 50.8% |

At half the size, `posit8_es1` in groups of 128 lands within 0.15% of the bf16
model's perplexity and 0.2% of the int8 grid at the same size. Weight error is
the relative Frobenius norm of the change to the weights. It is 2.5 times
larger for posits: next to a uniform grid under the same scales, posits are
coarser on the large and the middle-sized weights of a group and finer on the
very small ones. Perplexity does not follow that number. Group scales are what
matters for posits: going from one scale per channel to groups of 256 removes
most of the loss, and halving the group again buys about 0.03% each time for a
slightly larger file. The int8 grid barely reacts to group size.

The exponent width matters more. `posit8` as standardized, with two exponent
bits, is the worst choice for these weights: 0.5% above bf16 at the same size,
where taking one bit away (`posit8_es1`) or both (`posit8_es0`) stays within
0.15%. With the group scale putting the largest weight just under 1, extra
exponent bits buy dynamic range these weights do not use, and cost a fraction
bit where it matters. Those two rows come from a second run whose bf16
baseline measured 8.652: the same model differs by about 0.004 between runs,
which is the noise floor of all these comparisons.

With GPTQ, on the same model and test sets. Each number is perplexity above
the bf16 baseline of its own run (the two runs measured bf16 at 8.656 and
8.652):

| weights | round-to-nearest | GPTQ |
| --- | --- | --- |
| posit8_es1, per channel | 8.688 (+0.032) | 8.667 (+0.014) |
| posit8_es0, groups of 128 | 8.664 (+0.011) | 8.673 (+0.020) |
| posit8_es1, groups of 128 | 8.668 (+0.012) | 8.665 (+0.012) |
| posit8, groups of 128 | 8.698 (+0.045) | 8.669 (+0.016) |

GPTQ earns the most where plain rounding is weakest. It pulls the standard
`posit8` back from 0.5% above bf16 to 0.2%, and per-channel `posit8_es1` from
0.37% to 0.17%. Where group scales already keep the loss near the noise floor
it changes nothing, and for `posit8_es0` it is slightly worse; my guess is
that the format cannot represent small weights and GPTQ moves error onto them.
It pays for this with weight error, larger than round-to-nearest's in every
row (2.07% against 1.74% for `posit8_es1` in groups of 128). ARC-Easy stays
within noise throughout.

### Qwen3.5-9B through the codes-only runtime

A model too large for the card is measured with `--offload --frozen`: the
decoder layers stream from the CPU through the GPU one at a time, and the
quantized weights run as codes-only layers instead of being written into the
float model. Qwen3.5-9B is a vision-language model; only its language half is
loaded, every linear but the output head: 6.9 billion weights across 248
linear layers. Round-to-nearest in groups of 128, on the same card and test
sets.

| weights | perplexity | ARC-Easy acc | acc norm | weight error | size vs bf16 |
| --- | --- | --- | --- | --- | --- |
| bf16 | 7.9823 | 0.832 | 0.746 | | 100% |
| posit8_es1, groups of 128 | 7.9395 | 0.823 | 0.739 | 1.74% | 50.4% |
| posit8_es0, groups of 128 | 8.0263 | 0.830 | 0.740 | 2.02% | 50.4% |

The linears take 6.9 GB as codes against 13.8 GB; a complete file of the
model, everything else kept as it is, is 11.0 GB against 17.9 GB in bf16.
`posit8_es1` measures half a percent *below* the bf16 model here, and
`posit8_es0` half a percent above: at this size the exponent bit is worth
keeping. I would not count on rounding improving a model from one run on one
test set; the result that matters is that at half the size `posit8_es1` loses
nothing measurable. ARC-Easy moves by five questions at most, within its noise.
The same codes-only model measured 8.8912 and 8.8867 on a slice of the test
set in two runs that differed only in batch size, so differences under about
0.005 are noise here too.

The run writes a complete file per configuration. Checked afterwards on the
`posit8_es1` file: it holds the same codes as quantizing the model again,
tensor for tensor (427 of 427, the others byte for byte), and a model frozen
from the file computes logits identical to those of the codes-only model
measured in memory (largest difference 0, on logits up to 22.8).

## Command line

```bash
python -m positron demo                                   # the comparison above
python -m positron train --data mnist --weight-format posit16_es1 --out net.pnn
python -m positron inspect net.pnn [--json]

python -m positron prepare-data data/eval                 # evaluation sets as files, for offline machines
python -m positron llm --model Qwen/Qwen2.5-1.5B-Instruct --formats posit8_es1 --int-bits 8 --group-size 0,256,128,64
python -m positron llm --model Qwen/Qwen2.5-1.5B-Instruct --methods gptq --export out/ --json report.json
python -m positron llm --model Qwen/Qwen3.5-9B --offload --frozen --skip lm_head,visual --formats posit8_es1,posit8_es0 --export out/
```

`llm` loads a model once, measures it as it is, then quantizes and measures it
again for every combination of the lists given, restoring the weights between
runs. `--frozen` measures the posit configurations through codes-only layers
rather than through the float model, so no copy of the original weights is
kept. `--offload` streams the decoder layers from the CPU through the GPU one
at a time, slow but enough for a model larger than the card; the model is read
through the page cache, so with less memory available than its weights take,
every pass re-reads it from disk. For a
vision-language model such as Qwen3.5, `--skip lm_head,visual` leaves the
vision tower in float along with the output head. `--memory-floor 8` ends a
run once the system has less than that many GB available (Linux), so one that
outgrows its machine dies alone instead of tripping the kernel's OOM killer;
a cgroup limit on top keeps it from growing that far at all.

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
* A quantized language model stores codes and scale exponents, and `bake`
  writes back exactly the values those decode to. `bfloat16` holds every
  posit8 value, so a bf16 model computes with the stored weights unchanged.
  Where the dtype cannot hold them (posit16, and the int8 grid), the model is
  widened to float32 for the measurement rather than rounding twice.
* GPTQ keeps the scales it started from, and `freeze_from_file` builds its
  layers from the stored codes instead of rounding the values again.

## Limitations

* This is software emulation for research. It is not a fast posit runtime.
* `nn.Linear` and `nn.Conv2d` are quantized; batch norm and other layers are
  stored as they are, not folded. A `group_size` has to divide the layer's
  input width.
* Language-model quantization is weights only: activations, biases and the
  output head stay in float, and inference accumulates in the model's dtype,
  not in a quire.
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
