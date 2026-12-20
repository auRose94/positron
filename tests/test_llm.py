"""Quantizing a pretrained language model: GPTQ, codes-only layers, and measuring what it costs."""

from copy import deepcopy
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
import torch
from torch import nn
import torch.nn.functional as F

import positron as pt
import positron.bench
import positron.nn.frozen
from positron.bench import (
    OriginalWeights,
    QuantConfig,
    benchmark,
    format_report,
    freeze_from_file,
    parse_configs,
    relative_error,
    stored_layers,
    stored_weights,
)
from positron.evaluate import arc_easy, calibration_batches, loglikelihoods, perplexity
from positron.format import posit8_es1, posit16
from positron.llm import (
    HessianCollector,
    bake,
    collect_hessians,
    gptq,
    gptq_weights,
    quantize_linears,
    target_linears,
    uniform_quantize_weight,
)
from positron.nn.frozen import PositWeightLinear, freeze_from_stored, freeze_model, set_submodule
from positron.nn.quantize import clamp_codes_below_one, expand_exponents, quantize_weight_tensor, scaled_codes
from positron.offload import _available_bytes, available_memory_floor, decoder_layers, layers_on_cpu

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class Words:
    """A tokenizer that splits text on spaces: each distinct word is one token, unknown words share one."""

    pad_token_id = 0

    def __init__(self, corpus):
        self.ids = {"<pad>": 0}
        for word in corpus.split():
            self.ids.setdefault(word, len(self.ids))

    @property
    def vocab_size(self) -> int:
        return len(self.ids)

    @property
    def words(self) -> list[str]:
        """The vocabulary by token id."""
        return [word for word, _ in sorted(self.ids.items(), key=lambda item: item[1])]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self.ids.get(word, 1) for word in text.split()]}


class Bigram(nn.Module):
    """A language model whose next-token logits depend only on the token before."""

    def __init__(self, table):
        super().__init__()
        self.table = nn.Parameter(table, requires_grad=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        return SimpleNamespace(logits=self.table[input_ids])  # at each position: the next token's distribution


class Fixed(nn.Module):
    """A language model with the same logits at every position, whatever came before."""

    def __init__(self, logits):
        super().__init__()
        self.logits = nn.Parameter(logits, requires_grad=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        return SimpleNamespace(logits=self.logits.expand(*input_ids.shape, -1))


class Brief(nn.Module):
    """A language model that refuses a batch while the logits of the one before are still alive."""

    def __init__(self, vocab):
        super().__init__()
        self.table = nn.Parameter(torch.randn(vocab, vocab), requires_grad=False)
        self.previous = None

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        assert self.previous is None or self.previous() is None, "the batch before still holds its logits"
        logits = self.table[input_ids]  # a tensor of its own, each call
        self.previous = weakref.ref(logits)
        return SimpleNamespace(logits=logits)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.q_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x):
        length = x.shape[1]
        query, value = self.q_proj(x), self.v_proj(x)
        scores = (query @ query.mT) / query.shape[-1] ** 0.5
        future = torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), 1)
        attended = scores.masked_fill(future, float("-inf")).softmax(-1) @ value
        return x + self.out_proj(attended) + self.mlp(self.norm(x))


class TinyLM(nn.Module):
    """A small transformer with the module names a Hugging Face model has."""

    def __init__(self, vocab, width=16, depth=2):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([Block(width) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x)
        return SimpleNamespace(logits=self.lm_head(self.norm(x)))


def tiny_lm(vocab=32, seed=0) -> TinyLM:
    torch.manual_seed(seed)
    return TinyLM(vocab)


def corpus(seed, count, size=40) -> str:
    words = [f"w{index}" for index in range(size)]
    return " ".join(random.Random(seed).choice(words) for _ in range(count))


def calibration(words, n_samples=4, seq_len=12) -> list[torch.Tensor]:
    return calibration_batches(words, corpus(1, 200), n_samples=n_samples, seq_len=seq_len, batch_size=2)


def write_data(data_dir, files: dict[str, list[dict]]) -> None:
    for name, rows in files.items():
        (data_dir / name).write_text("".join(json.dumps(row) + "\n" for row in rows))


def lm_with_data(tmp_path, seed=0) -> tuple[TinyLM, Words]:
    """A tiny model and a prepared evaluation directory its vocabulary covers."""
    words = Words(corpus(0, 60) + " Question: Answer:")
    vocabulary = list(words.ids)
    write_data(
        tmp_path,
        {
            "wikitext-2-raw.train.jsonl": [{"text": " ".join(random.Random(1).choice(vocabulary) for _ in range(400))}],
            "wikitext-2-raw.test.jsonl": [{"text": " ".join(random.Random(2).choice(vocabulary) for _ in range(150))}],
            "arc-easy.validation.jsonl": [
                {"question": "q", "choices": random.Random(index).sample(vocabulary[1:], 3), "answerIndex": index % 3}
                for index in range(8)
            ],
        },
    )
    return tiny_lm(words.vocab_size, seed), words


def arc_rows() -> list[dict]:
    return [
        {"question": "Which is heavy", "choices": ["bb", "zz", "yy"], "answerIndex": 0},
        {"question": "Which is long", "choices": ["bb bb bb", "a" * 30], "answerIndex": 1},
        {"question": "Which is short", "choices": ["bb", "a" * 30], "answerIndex": 0},
    ]


def posit_columns(weights, fmt, group_size):
    """Round-to-nearest's own scales, as a GPTQ column quantizer."""
    scales = [quantize_weight_tensor(w, fmt, group_size).exponents for w in weights]
    full = torch.stack([expand_exponents(scale, tuple(weights[0].shape)) for scale in scales])

    def quantize_column(index, candidates):
        exponent = full[:, :, index]
        codes = clamp_codes_below_one(pt.encode(torch.ldexp(candidates.to(torch.float64), -exponent), fmt), fmt)
        return torch.ldexp(pt.decode(codes, fmt), exponent).to(candidates.dtype)

    return quantize_column


# --- measuring what quantization costs ----------------------------------------------------------------------------


def test_perplexity_counts_every_token_once():
    torch.manual_seed(0)
    words = Words(" ".join(f"w{index}" for index in range(12)))
    table = torch.randn(words.vocab_size, words.vocab_size)
    ids = torch.randint(1, words.vocab_size, (50,)).tolist()  # never the padding id
    text = " ".join(words.words[index] for index in ids)
    log_probs = torch.log_softmax(table, dim=-1)
    expected = math.exp(sum(-log_probs[a, b] for a, b in zip(ids[:-1], ids[1:])).item() / (len(ids) - 1))

    whole = perplexity(Bigram(table), words, text, max_length=len(ids), stride=1, batch_size=1)
    assert whole == pytest.approx(expected, rel=1e-5)
    # overlapping windows, however batched, score the same tokens
    for max_length, stride, batch_size in ((9, 4, 3), (9, 4, 1), (16, 5, 4), (30, 29, 5)):
        windowed = perplexity(Bigram(table), words, text, max_length, stride, batch_size)
        assert windowed == pytest.approx(whole, rel=1e-6)

    # windows that do not overlap cannot score their first token: it has no context
    disjoint = perplexity(Bigram(table), words, text, max_length=7, stride=7, batch_size=2)
    spans = [ids[begin : begin + 7] for begin in range(0, len(ids), 7)]
    nll = sum(-log_probs[a, b] for span in spans for a, b in zip(span[:-1], span[1:]))
    assert disjoint == pytest.approx(math.exp(nll / sum(len(span) - 1 for span in spans)), rel=1e-5)


def test_loglikelihoods_sums_the_continuation_tokens():
    torch.manual_seed(0)
    words = Words(" ".join(f"w{index}" for index in range(12)))
    table = torch.randn(words.vocab_size, words.vocab_size)
    log_probs = torch.log_softmax(table, dim=-1).double()
    contexts = ["w1 w2", "w3", "w4 w5 w6"]
    continuations = [" w7 w8", " w9 w10 w11", " w0"]
    expected = []
    for context, continuation in zip(contexts, continuations):
        ids = words(context + continuation)["input_ids"]
        start = len(words(context)["input_ids"])
        expected.append(sum(log_probs[a, b] for a, b in zip(ids[start - 1 : -1], ids[start:])).item())

    scores = loglikelihoods(Bigram(table), words, contexts, continuations, batch_size=3)
    assert scores.dtype == torch.float64 and scores.tolist() == pytest.approx(expected, rel=1e-5)
    one_at_a_time = loglikelihoods(Bigram(table), words, contexts, continuations, batch_size=1)
    assert one_at_a_time.tolist() == pytest.approx(expected, rel=1e-5)


def test_arc_easy_scores_like_the_evaluation_harness(tmp_path):
    # "bb" is the model's favourite token, "aaa..." its second choice, everything else unlikely;
    # the long favourite wins per byte, the single one wins in total
    words = Words("Question: Answer: bb zz yy " + "a" * 30)
    logits = torch.zeros(words.vocab_size)
    logits[words.ids["bb"]] = 3.0
    logits[words.ids["a" * 30]] = 1.5
    write_data(tmp_path, {"arc-easy.validation.jsonl": arc_rows()})
    log_probs = torch.log_softmax(logits, dim=-1)

    def score(text):
        return sum(log_probs[words.ids[word]] for word in text.split()).item()

    acc = acc_norm = 0
    for row in arc_rows():
        scores = [score(" " + choice) for choice in row["choices"]]
        normalized = [value / len((" " + choice).encode()) for value, choice in zip(scores, row["choices"])]
        acc += scores.index(max(scores)) == row["answerIndex"]
        acc_norm += normalized.index(max(normalized)) == row["answerIndex"]

    assert (acc, acc_norm) == (2, 2)  # each metric gets exactly one of the two mixed questions wrong
    scores = arc_easy(Fixed(logits), words, "validation", batch_size=2, data_dir=tmp_path)
    assert scores == {"acc": acc / 3, "acc_norm": acc_norm / 3, "n": 3}
    assert arc_easy(Fixed(logits), words, "validation", limit=2, batch_size=2, data_dir=tmp_path)["n"] == 2


def test_evaluation_holds_one_batch_of_logits_at_a_time():
    """The batch before's logits are released before the next batch runs: the peak is one batch's, not two."""
    torch.manual_seed(0)
    words = Words(corpus(0, 40))
    model = Brief(words.vocab_size)
    assert perplexity(model, words, corpus(1, 60), max_length=8, stride=4, batch_size=2) > 1
    assert loglikelihoods(model, words, ["w1 w2"] * 5, [" w3"] * 5, batch_size=2).shape == (5,)


def test_calibration_batches_are_seeded_windows():
    words = Words(corpus(0, 40))
    flat = torch.tensor(words(corpus(3, 500))["input_ids"])
    batches = calibration_batches(words, corpus(3, 500), n_samples=5, seq_len=20, batch_size=2)
    assert [tuple(batch.shape) for batch in batches] == [(2, 20), (2, 20), (1, 20)]
    for row in torch.cat(batches):  # every window is a stretch of the text
        assert any(torch.equal(flat[start : start + 20], row) for start in range(flat.numel() - 20))
    again = calibration_batches(words, corpus(3, 500), n_samples=5, seq_len=20, batch_size=2)
    assert all(torch.equal(a, b) for a, b in zip(again, batches))


# --- the uniform integer baseline ----------------------------------------------------------------------------------


@pytest.mark.parametrize("group_size", [None, 16])
def test_uniform_quantization_is_a_symmetric_grid(group_size):
    torch.manual_seed(0)
    w = torch.randn(8, 64) * 0.3
    uniform = uniform_quantize_weight(w, 8, group_size)
    magnitude = w.abs()
    magnitude = magnitude.unflatten(1, (-1, group_size)).amax(-1) if group_size else magnitude.amax(1, keepdim=True)
    step = (magnitude / 127).reshape(8, -1, 1).expand(8, -1, group_size or 64).reshape(w.shape)

    assert uniform.codes.dtype == torch.int8 and int(uniform.codes.abs().max()) == 127
    assert torch.all((uniform.values - w).abs() <= step / 2 + 1e-9)  # the nearest multiple of the step
    assert torch.allclose((uniform.values / step).round() * step, uniform.values)
    assert uniform.stored_bytes == 512 + 2 * (8 if group_size is None else 32)


# --- GPTQ ----------------------------------------------------------------------------------------------------------


def test_hessians_are_twice_x_transpose_x():
    torch.manual_seed(0)
    layer = nn.Linear(6, 3)
    batches = [torch.randn(2, 5, 6), torch.randn(4, 6)]
    with HessianCollector({"": layer}) as collector:
        for batch in batches:
            layer(batch)
    hessian = collector.hessians[""]
    rows = [batch.reshape(-1, 6) for batch in batches]
    expected = 2 * (rows[0].mT @ rows[0] + rows[1].mT @ rows[1])
    assert hessian.dtype == torch.float32 and hessian.device.type == "cpu"
    assert torch.allclose(hessian, expected, rtol=1e-5, atol=1e-4)

    before = hessian.clone()
    layer(torch.randn(4, 6))
    assert torch.equal(hessian, before)  # the hooks are gone once the collector exits


def test_collect_hessians_covers_every_target_linear():
    model = tiny_lm()
    targets = target_linears(model)
    hessians = collect_hessians(model, targets, calibration(Words(corpus(0, 40))))
    assert set(hessians) == set(targets) == set(target_linears(model))
    for name, module in targets.items():
        assert hessians[name].shape == (module.in_features, module.in_features)
        assert torch.all(torch.diagonal(hessians[name]) > 0)  # every input fired


def test_gptq_with_an_identity_hessian_is_round_to_nearest():
    fmt = posit8_es1
    weights = (torch.randn(4, 32, 48) * 0.02).double()  # float32-exact, as a model's weights are
    quantized = gptq(weights, torch.eye(48).expand(4, 48, 48), posit_columns(weights, fmt, 16), damping=0.0)
    for index in range(4):
        assert torch.equal(quantized[index].double(), quantize_weight_tensor(weights[index], fmt, 16).values)


def test_gptq_trades_weight_error_for_less_error_on_the_calibration_inputs():
    fmt = posit8_es1
    torch.manual_seed(0)
    inputs = (torch.randn(6000, 48) @ (torch.randn(48, 48) / 48 ** 0.5) + 0.3 * torch.randn(6000, 48)).double()
    weights = (torch.randn(4, 32, 48) * 0.02).double()
    rtn = torch.stack([quantize_weight_tensor(w, fmt, 16).values for w in weights])
    hessian = (2 * inputs.mT @ inputs).float().expand(4, 48, 48)
    quantized = gptq(weights, hessian, posit_columns(weights, fmt, 16)).double()

    def seen_by_inputs(change):
        return ((change @ inputs.mT) ** 2).sum().item()

    assert seen_by_inputs(quantized - weights) < 0.9 * seen_by_inputs(rtn - weights)
    assert (quantized - weights).square().sum() > (rtn - weights).square().sum()  # paid for in weight error


def test_gptq_leaves_its_inputs_alone():
    torch.manual_seed(0)
    weights = torch.randn(2, 16, 32)  # float32 on the caller's device: the tempting case to work in place
    hessians = torch.eye(32).repeat(2, 1, 1) * 3
    originals = weights.clone(), hessians.clone()
    gptq(weights, hessians, posit_columns(weights, posit8_es1, 16))
    assert torch.equal(weights, originals[0]) and torch.equal(hessians, originals[1])


def test_gptq_rejects_mismatched_shapes():
    weights = torch.randn(4, 32, 48)
    with pytest.raises(ValueError, match="weights"):
        gptq(weights, torch.eye(47).expand(4, 47, 47), posit_columns(weights, posit8_es1, 16))


@pytest.mark.parametrize("group_size", [None, 16])
def test_gptq_weights_keeps_the_scales_of_the_originals(group_size):
    fmt = posit8_es1
    torch.manual_seed(0)
    inputs = torch.randn(2000, 48)
    weights = list(torch.randn(4, 32, 48) * 0.02)
    quantized = gptq_weights(weights, [2 * inputs.mT @ inputs] * 4, fmt, group_size)
    for w, q in zip(weights, quantized):
        assert q.format is fmt and q.group_size == group_size
        assert torch.equal(q.exponents.reshape(-1), quantize_weight_tensor(w, fmt, group_size).exponents.reshape(-1))
        assert torch.equal(scaled_codes(q.values, q.exponents, fmt), q.codes)  # values are exactly the stored posits
        assert torch.equal(q.values, q.values.float().double())  # and come through the float32 run exactly


# --- quantizing a model --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("group_size", [None, 16])
def test_quantizing_twice_changes_nothing(group_size):
    torch.manual_seed(0)
    w = torch.randn(16, 64) * 0.3 + 0.05
    first = quantize_weight_tensor(w, posit8_es1, group_size)
    again = quantize_weight_tensor(first.values, posit8_es1, group_size)
    assert torch.equal(again.codes, first.codes) and torch.equal(again.exponents, first.exponents)


def test_posit_layer_scales_per_group():
    layer = pt.PositLinear(64, 8, config=pt.PositConfig(weight=posit8_es1, group_size=16))
    expected = quantize_weight_tensor(layer.weight.detach(), posit8_es1, 16)
    assert layer.weight_exponents().shape == (8, 4)
    assert torch.equal(layer.weight_codes().to(torch.int64), expected.codes.to(torch.int64))
    assert torch.equal(layer.effective_weight(), expected.values.to(layer.weight.dtype))


def test_quantize_linears_round_to_nearest():
    model = tiny_lm()
    targets = target_linears(model)
    quantized = quantize_linears(model, posit8_es1, group_size=8)
    assert set(quantized) == set(targets)
    for name, module in targets.items():
        expected = quantize_weight_tensor(module.weight.detach(), posit8_es1, 8)
        assert quantized[name].codes.dtype == torch.uint8 and quantized[name].codes.device.type == "cpu"
        assert torch.equal(quantized[name].codes, expected.codes)
        assert torch.equal(quantized[name].exponents, expected.exponents)
    assert "lm_head" in quantize_linears(model, posit8_es1, group_size=8, skip=())  # the head is skipped by default only
    narrow = quantize_linears(model, None, bits=4, group_size=8)
    assert set(narrow) == set(targets) and all(int(w.codes.abs().max()) <= 7 for w in narrow.values())


def test_quantize_linears_with_gptq():
    model = tiny_lm()
    hessians = collect_hessians(model, target_linears(model), calibration(Words(corpus(0, 40))))
    quantized = quantize_linears(model, posit8_es1, group_size=8, method="gptq", hessians=hessians)
    assert set(quantized) == set(target_linears(model))
    assert all(q.codes.device.type == "cpu" for q in quantized.values())
    assert 0 < relative_error(quantized, model) < 0.2


def test_quantize_linears_refuses_what_it_cannot_do():
    model = tiny_lm()
    with pytest.raises(ValueError, match="exactly one"):
        quantize_linears(model, posit8_es1, bits=8)
    with pytest.raises(ValueError, match="exactly one"):
        quantize_linears(model, None)
    with pytest.raises(ValueError, match="rtn or gptq"):
        quantize_linears(model, posit8_es1, method="awq")
    with pytest.raises(ValueError, match="Hessians"):
        quantize_linears(model, posit8_es1, method="gptq")


@pytest.mark.parametrize("device", [None, *DEVICES])
def test_relative_error_is_the_frobenius_ratio(device):
    model = tiny_lm()
    quantized = quantize_linears(model, posit8_es1, group_size=8)
    change = before = 0.0
    for name, q in quantized.items():
        original = model.get_submodule(name).weight.detach().double()
        change += (q.values - original).square().sum().item()
        before += original.square().sum().item()
    assert relative_error(quantized, model, device) == pytest.approx((change / before) ** 0.5, rel=1e-6)
    assert all(q.codes.device.type == "cpu" for q in quantized.values())  # wherever it was computed, the codes stay put


def test_bake_writes_values_and_widens_only_a_too_narrow_dtype():
    model = tiny_lm().to(torch.bfloat16)
    quantized = quantize_linears(model, posit8_es1, group_size=8)
    bake(model, quantized)
    assert all(parameter.dtype == torch.bfloat16 for parameter in model.parameters())  # posit8 fits bfloat16
    for name, q in quantized.items():
        assert torch.equal(model.get_submodule(name).weight, q.values.to(torch.bfloat16))

    uniform = quantize_linears(model, None, bits=8, group_size=8)
    bake(model, uniform)
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    for name, u in uniform.items():
        assert torch.equal(model.get_submodule(name).weight, u.values)


# --- codes-only layers ---------------------------------------------------------------------------------------------


def test_codes_only_layer_holds_what_round_to_nearest_computes():
    torch.manual_seed(0)
    linear = nn.Linear(64, 8)
    layer = PositWeightLinear.from_linear(linear, posit8_es1, group_size=16)
    quantized = quantize_weight_tensor(linear.weight.detach(), posit8_es1, 16)
    assert layer.weight_codes.dtype == torch.uint8 and layer.weight_exponents.dtype == torch.int16
    assert torch.equal(layer.weight_codes.to(torch.int64), quantized.codes.to(torch.int64))
    assert torch.equal(layer.weight_exponents.to(torch.int64).reshape(-1), quantized.exponents.reshape(-1))
    assert torch.equal(layer.weight, quantized.values.float())
    assert (layer.in_features, layer.out_features) == (64, 8)
    assert layer.stored_bytes == 64 * 8 + 2 * 8 * 4  # a byte per code, two per group
    assert layer.state_dict()["bias"] is not None and "weight" not in layer.state_dict()

    x = torch.randn(3, 5, 64)
    torch.testing.assert_close(layer(x), F.linear(x, quantized.values.float(), linear.bias))


def test_codes_only_layer_chooses_a_compute_dtype_that_holds_the_format():
    torch.manual_seed(0)
    linear = nn.Linear(64, 8).to(torch.bfloat16)
    eight = PositWeightLinear.from_linear(linear, posit8_es1, group_size=16)
    assert eight.compute_dtype == torch.bfloat16  # bfloat16 holds every posit8_es1 value
    torch.testing.assert_close(eight.weight, quantize_weight_tensor(linear.weight.detach(), posit8_es1, 16).values.to(torch.bfloat16))
    sixteen = PositWeightLinear.from_linear(linear, posit16, group_size=16)  # ...but not posit16's
    assert sixteen.compute_dtype == torch.float32 and sixteen.weight_codes.dtype == torch.int16
    expected = quantize_weight_tensor(linear.weight.detach(), posit16, 16)
    assert torch.equal(sixteen.weight_codes.to(torch.int64) & 0xFFFF, expected.codes)  # wrapped negatives come back
    assert torch.equal(sixteen.weight, expected.values.float())
    with pytest.raises(ValueError, match="cannot hold"):
        PositWeightLinear.from_linear(nn.Linear(64, 8), posit16, 16, compute_dtype=torch.float16)


def test_codes_only_layer_survives_a_state_dict_round_trip():
    torch.manual_seed(0)
    layer = PositWeightLinear.from_linear(nn.Linear(64, 8), posit8_es1, group_size=16)
    blank = PositWeightLinear(torch.zeros(8, 64, dtype=torch.uint8), torch.zeros(8, 4, dtype=torch.int16), posit8_es1, torch.zeros(8))
    blank.load_state_dict(layer.state_dict())
    assert torch.equal(blank.weight, layer.weight)


def test_freeze_model_swaps_every_linear_but_the_head():
    model = tiny_lm()
    expected = {name for name, module in model.named_modules() if isinstance(module, nn.Linear) and "lm_head" not in name}
    stored = freeze_model(model, posit8_es1, group_size=8)
    frozen = {name for name, module in model.named_modules() if isinstance(module, PositWeightLinear)}
    assert frozen == expected and type(model.lm_head) is nn.Linear
    assert stored == sum(model.get_submodule(name).stored_bytes for name in frozen)

    baked = tiny_lm()  # the same model with round-to-nearest weights written in computes the same thing
    bake(baked, quantize_linears(baked, posit8_es1, group_size=8))
    ids = torch.randint(0, 32, (2, 9))
    assert torch.allclose(model(ids).logits, baked(ids).logits)


def test_freezing_puts_the_originals_back_untouched():
    model = tiny_lm()
    ids = torch.randint(0, 32, (2, 9))
    expected = model(ids).logits
    quantized = quantize_linears(model, posit8_es1, group_size=8)
    aside = {}
    freeze_from_stored(model, {name: (q.codes, q.format, q.exponents) for name, q in quantized.items()}, aside=aside)
    frozen = model(ids).logits
    assert set(aside) == set(quantized) and not torch.equal(frozen, expected)
    for name, module in aside.items():
        set_submodule(model, name, module)
    assert torch.equal(model(ids).logits, expected)


def test_freezing_shares_the_codes_it_is_given():
    """A frozen layer keeps the codes it was handed rather than a copy: freezing a quantized model costs no memory."""
    model = tiny_lm()
    quantized = quantize_linears(model, posit8_es1, group_size=8)
    freeze_from_stored(model, stored_layers(quantized))
    for name, weight in quantized.items():
        assert model.get_submodule(name).weight_codes.data_ptr() == weight.codes.data_ptr()


def test_a_frozen_layer_sits_where_the_layer_it_replaced_did():
    model = tiny_lm()
    quantized = quantize_linears(model, posit8_es1, group_size=8)
    model.to("meta")  # a second device, without one: it only records where a tensor lives
    freeze_from_stored(model, stored_layers(quantized))
    for name in quantized:
        assert model.get_submodule(name).weight_codes.device.type == "meta"


def test_frozen_layers_hold_exactly_what_a_file_stores(tmp_path):
    model = tiny_lm()
    hessians = collect_hessians(model, target_linears(model), calibration(Words(corpus(0, 40))))
    quantized = quantize_linears(model, posit8_es1, group_size=8, method="gptq", hessians=hessians)
    path = tmp_path / "gptq.pnn"
    pt.save(model, path, quantized=stored_weights(quantized))
    header, _ = pt.read(path)
    assert sum(isinstance(record[2], list) for record in header["tensors"]) == len(quantized)  # stored as posits

    baked = tiny_lm()
    bake(baked, quantized)
    frozen = tiny_lm()
    layers = lambda: [module for module in frozen.modules() if isinstance(module, PositWeightLinear)]
    expected = sum(q.codes.numel() + 2 * q.exponents.numel() for q in quantized.values())  # a byte per code, two per scale
    assert freeze_from_file(frozen, path) == expected
    assert sum(module.stored_bytes for module in layers()) == expected
    for name, q in quantized.items():
        stored = frozen.get_submodule(name).weight_codes.to(torch.int64)
        assert torch.equal(stored, q.codes.to(torch.int64))  # GPTQ's choices, not re-rounded
    ids = torch.randint(0, 32, (2, 9))
    assert torch.allclose(frozen(ids).logits, baked(ids).logits)


# --- models larger than the device ----------------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_layers_on_cpu_streams_the_decoder_blocks(device):
    model = tiny_lm()
    ids = torch.randint(0, 32, (2, 9))
    expected = model(ids).logits
    with layers_on_cpu(model, device) as layers:
        assert layers is model.blocks and decoder_layers(model) is model.blocks
        assert all(parameter.device.type == "cpu" for parameter in layers.parameters())
        assert model.embed.weight.device.type == torch.device(device).type  # everything else sits on the device
        before = [parameter.data_ptr() for parameter in layers.parameters()]
        out = model(ids.to(device)).logits
        assert out.device.type == torch.device(device).type
        assert all(parameter.device.type == "cpu" for parameter in layers.parameters())  # streamed back after the pass
        assert [parameter.data_ptr() for parameter in layers.parameters()] == before  # as the same tensors, not fresh copies
        assert torch.allclose(out.cpu(), expected, atol=1e-5)
    assert all(parameter.device.type == "cpu" for parameter in model.blocks.parameters())


@pytest.mark.parametrize("device", DEVICES)
def test_layers_on_cpu_streams_codes_only_layers(device):
    model = tiny_lm()
    ids = torch.randint(0, 32, (2, 9))
    freeze_model(model, posit8_es1, group_size=8)
    expected = model(ids).logits
    with layers_on_cpu(model, device) as layers:
        out = model(ids.to(device)).logits
        assert all(buffer.device.type == "cpu" for layer in layers for buffer in layer.buffers())  # streamed back
    assert torch.allclose(out.cpu(), expected, atol=1e-4)


def test_memory_floor_reads_linux_and_is_silent_when_off():
    available = _available_bytes()
    assert available is None or available > 0
    with available_memory_floor(0):  # off
        pass
    with available_memory_floor(1e-12):  # a floor no system can fall under
        pass


def test_decoder_layers_is_the_heaviest_module_list():
    assert decoder_layers(tiny_lm()) is not None
    with pytest.raises(ValueError, match="decoder"):
        decoder_layers(nn.Linear(4, 4))


# --- the benchmark -------------------------------------------------------------------------------------------------


def test_parse_configs_crosses_group_sizes_formats_and_methods():
    configs = parse_configs("posit8_es1,posit16", "8,4", "0,64", "rtn,gptq")
    assert [str(config) for config in configs[:8]] == [
        "posit8_es1 per-channel rtn",
        "posit8_es1 per-channel gptq",
        "posit16 per-channel rtn",
        "posit16 per-channel gptq",
        "int8 per-channel rtn",
        "int8 per-channel gptq",
        "int4 per-channel rtn",
        "int4 per-channel gptq",
    ]
    assert [str(config) for config in configs[8:]] == [str(config).replace("per-channel", "g64") for config in configs[:8]]
    assert parse_configs("", "", "128", "rtn") == []


def test_llm_command_options():
    from positron.cli import _benchmark_options, build_parser

    args = build_parser().parse_args(
        ["llm", "--model", "Qwen/Qwen3.5-9B", "--offload", "--skip", "lm_head,visual", "--frozen", "--memory-floor", "0"]
    )
    options = _benchmark_options(args)
    assert args.offload and options["skip"] == ("lm_head", "visual") and options["arc_batch_size"] == 16
    assert options["frozen"] and options["memory_floor"] == 0 and options["scratch_dir"] == "positron-scratch"
    assert _benchmark_options(build_parser().parse_args(["llm", "--model", "x"]))["skip"] == ("lm_head",)
    args = build_parser().parse_args(["llm", "--model", "x", "--arc-limit", "0", "--arc-batch-size", "64"])
    options = _benchmark_options(args)
    assert options["arc_split"] is None and options["arc_batch_size"] == 64


def test_original_weights_restore_from_a_checkpoint_or_from_copies(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    for checkpoint in (None, str(tmp_path)):
        model = tiny_lm()
        saved = deepcopy(model.state_dict())
        if checkpoint:
            safetensors.save_model(model, tmp_path / "model.safetensors")
        originals = OriginalWeights(model, target_linears(model), checkpoint)
        assert bool(originals.copies) == (checkpoint is None) and bool(originals.files) == bool(checkpoint)
        with torch.no_grad():
            for name in target_linears(model):
                model.get_submodule(name).weight.add_(1.0)
        originals.restore(model)
        for name in target_linears(model):
            assert torch.equal(model.get_submodule(name).weight, saved[name + ".weight"])


def test_original_weights_fall_back_to_disk(tmp_path):
    model = tiny_lm()
    saved = deepcopy(model.state_dict())
    scratch = tmp_path / "scratch"
    checkpoint = tmp_path / "no-checkpoint-here"
    originals = OriginalWeights(model, target_linears(model), checkpoint, scratch_dir=scratch)
    assert not originals.copies and set(originals.scratch) == set(target_linears(model))
    with torch.no_grad():
        for name in target_linears(model):
            model.get_submodule(name).weight.add_(1.0)
    originals.restore(model)
    for name in target_linears(model):
        assert torch.equal(model.get_submodule(name).weight, saved[name + ".weight"])
    originals.release()
    assert list(scratch.iterdir()) == []  # the scratch file is removed once it is done with


@pytest.mark.parametrize("frozen", [False, True])
def test_benchmark_measures_restores_and_exports(tmp_path, frozen):
    model, words = lm_with_data(tmp_path)
    before = deepcopy(model.state_dict())
    configs = [
        QuantConfig(posit8_es1, group_size=8),
        QuantConfig(posit8_es1, group_size=8, method="gptq"),
        QuantConfig(None, bits=8, group_size=8),
    ]
    report = benchmark(
        model,
        words,
        configs,
        data_dir=tmp_path,
        calibration=4,
        seq_len=12,
        batch_size=2,
        arc_split="validation",
        eval_chars=1500,
        export_dir=tmp_path / "out",
        frozen=frozen,
        scratch_dir=tmp_path / "scratch",
        log=lambda *_: None,
    )
    assert report["model"] is None
    assert report["baseline"]["perplexity"] > 1 and report["baseline"]["n"] == 8
    assert [row["config"] for row in report["rows"]] == ["posit8_es1 g8 rtn", "posit8_es1 g8 gptq", "int8 g8 rtn"]
    for row in report["rows"]:
        assert row["perplexity"] > 1 and 0 < row["weight_error"] < 0.5 and 0 < row["size_vs_original"] < 1
        assert 0 <= row["acc"] <= 1 and 0 <= row["acc_norm"] <= 1 and row["n"] == 8
        assert ("file" in row) == row["config"].startswith("posit")  # only posit models are written out
    for row in report["rows"][:2]:
        assert row["file_bytes"] > row["stored_bytes"] and Path(row["file"]).is_file()
        header, _ = pt.read(row["file"])
        assert any(isinstance(record[2], list) for record in header["tensors"])  # codes, not floats
    for name, tensor in model.state_dict().items():  # measured, then put back exactly
        assert torch.equal(tensor, before[name]) and tensor.dtype == torch.float32
    assert not list((tmp_path / "scratch").glob("*.pt"))
    table = format_report(report)
    assert "baseline" in table and all(row["config"] in table for row in report["rows"])


def test_freeze_from_file_freezes_each_layer_as_it_is_read(tmp_path, monkeypatch):
    """A file is read one tensor at a time, each dropped once its layer is built: one larger than memory can be frozen from."""
    quantized = quantize_linears(tiny_lm(), posit8_es1, group_size=8)
    path = tmp_path / "rtn.pnn"
    pt.save(tiny_lm(), path, quantized=stored_weights(quantized))
    events = []
    read, replace = pt.WeightFile.blob, positron.nn.frozen.set_submodule
    monkeypatch.setattr(pt.WeightFile, "blob", lambda self, record: events.append("read") or read(self, record))
    monkeypatch.setattr(positron.nn.frozen, "set_submodule", lambda model, name, layer: (events.append("layer"), replace(model, name, layer))[1])

    frozen = tiny_lm()
    assert freeze_from_file(frozen, path) == sum(q.codes.numel() + 2 * q.exponents.numel() for q in quantized.values())
    assert events == ["read", "layer"] * len(quantized)


@pytest.mark.parametrize("frozen", [False, True])
def test_benchmark_drops_each_configuration_before_quantizing_the_next(tmp_path, frozen, monkeypatch):
    """Two configurations' codes never sit in memory together: for a large model that is the whole machine."""
    model, words = lm_with_data(tmp_path)
    previous, real = [], positron.bench.quantize_linears

    def quantize(*args, **kwargs):
        assert not previous or all(gone() is None for gone in previous.pop()), "the configuration before still holds its codes"
        quantized = real(*args, **kwargs)
        previous.append([weakref.ref(weight) for weight in quantized.values()])
        return quantized

    monkeypatch.setattr(positron.bench, "quantize_linears", quantize)
    report = benchmark(
        model,
        words,
        [QuantConfig(posit8_es1, group_size=8)] * 2,
        data_dir=tmp_path,
        calibration=4,
        seq_len=12,
        batch_size=2,
        eval_chars=600,
        frozen=frozen,
        scratch_dir=tmp_path / "scratch",
        log=lambda *_: None,
    )
    assert len(report["rows"]) == 2 and all(gone() is None for gone in previous[0])  # the last is gone too


def test_freeze_from_file_needs_posit_weights(tmp_path):
    model = tiny_lm()
    path = tmp_path / "float.pnn"
    pt.save(model, path)
    with pytest.raises(ValueError, match="no posit weights"):
        freeze_from_file(model, path)
