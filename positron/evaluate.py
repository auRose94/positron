"""Measuring what quantization costs a language model.

Perplexity is the standard sliding-window number (2048 tokens of context,
stride 1024).  ARC-Easy is scored zero-shot the way lm-evaluation-harness
does it: the answer whose continuation has the highest log-likelihood wins,
and ``acc_norm`` divides by the continuation's length in bytes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn

ARC_PROMPT = "Question: {question}\nAnswer:"


def _device(model) -> torch.device:
    """Where the model computes: a parameter that is not offloaded to the CPU, if there is one."""
    for parameter in model.parameters():
        if parameter.device.type != "cpu":
            return parameter.device
    return next(model.parameters()).device


def _token_nll(logits: torch.Tensor, labels: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """Summed negative log-likelihood of each sequence's labelled tokens, computed in chunks."""
    targets = labels[:, 1:].reshape(-1)
    nll = torch.zeros(targets.numel(), dtype=torch.float64, device=logits.device)
    flat = logits[:, :-1].reshape(-1, logits.shape[-1])
    for begin in range(0, targets.numel(), chunk):
        end = min(begin + chunk, targets.numel())
        nll[begin:end] = nn.functional.cross_entropy(
            flat[begin:end].float(), targets[begin:end], reduction="none", ignore_index=-100
        ).double()
    return nll.view(labels.shape[0], -1).sum(dim=1)


def _sequence_nll(model, input_ids: torch.Tensor, labels: torch.Tensor, **kwargs) -> torch.Tensor:
    """Each sequence's summed negative log-likelihood for one batch.

    The logits are this function's alone, so they are gone before the caller's
    next batch is computed.  A head over a large vocabulary makes several
    gigabytes of them per batch; held in the caller they would meet the next
    batch's.
    """
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits
    return _token_nll(logits, labels)


@torch.no_grad()
def perplexity(model, tokenizer, text: str, max_length: int = 2048, stride: int = 1024, batch_size: int = 2) -> float:
    """Perplexity over ``text``: the mean negative log-likelihood of its tokens under sliding windows.

    Windows of ``max_length`` tokens advance by ``stride``.  With a stride
    shorter than the window every token is scored exactly once, in the first
    window that holds it; windows that do not overlap leave their first token
    unscored, as it has no context.
    """
    ids = torch.tensor(tokenizer(text, add_special_tokens=False)["input_ids"], dtype=torch.long)
    windows, previous_end = [], 0
    for begin in range(0, ids.numel(), stride):
        end = min(begin + max_length, ids.numel())
        if end <= previous_end:  # a window the one before already covered adds nothing
            continue
        targets = ids[begin:end].clone()
        targets[: -(end - previous_end)] = -100  # only the new tokens count
        windows.append((ids[begin:end], targets))
        previous_end = end
    device = _device(model)
    total = torch.zeros((), dtype=torch.float64, device=device)
    count = 0
    for begin in range(0, len(windows), batch_size):
        batch = windows[begin : begin + batch_size]
        lengths = {w[0].numel() for w in batch}
        groups = [[w for w in batch if w[0].numel() == length] for length in sorted(lengths, reverse=True)]
        for group in groups:
            input_ids = torch.stack([w[0] for w in group]).to(device)
            labels = torch.stack([w[1] for w in group]).to(device)
            total += _sequence_nll(model, input_ids, labels).sum()
            count += int((labels[:, 1:] != -100).sum())
    return math.exp(total.item() / count)


@torch.no_grad()
def loglikelihoods(model, tokenizer, contexts: list[str], continuations: list[str], batch_size: int = 16) -> torch.Tensor:
    """Log-likelihood of each continuation given its context."""
    whole = [tokenizer(context + continuation, add_special_tokens=False)["input_ids"] for context, continuation in zip(contexts, continuations)]
    context_lengths = [len(tokenizer(context, add_special_tokens=False)["input_ids"]) for context in contexts]
    device, pad = _device(model), tokenizer.pad_token_id or 0
    scores = []
    for begin in range(0, len(whole), batch_size):
        batch = whole[begin : begin + batch_size]
        width = max(len(sequence) for sequence in batch)
        input_ids = torch.full((len(batch), width), pad, dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        for row, sequence in enumerate(batch):
            input_ids[row, : len(sequence)] = torch.tensor(sequence)
            labels[row, context_lengths[begin + row] : len(sequence)] = torch.tensor(sequence[context_lengths[begin + row] :])
        attention = torch.zeros_like(input_ids)  # by length: a real token may equal the padding id
        for row, sequence in enumerate(batch):
            attention[row, : len(sequence)] = 1
        nll = _sequence_nll(model, input_ids.to(device), labels.to(device), attention_mask=attention.to(device))
        scores.extend((-nll).tolist())
    return torch.tensor(scores, dtype=torch.float64)


def arc_easy(model, tokenizer, split="validation", limit: int | None = None, batch_size: int = 16, data_dir=None) -> dict:
    """Zero-shot accuracy on ARC-Easy: ``{"acc": ..., "acc_norm": ..., "n": ...}``."""
    examples = load_examples("arc-easy", split, data_dir)[:limit]
    contexts, continuations, sizes, golds = [], [], [], []
    for example in examples:
        choices = example["choices"]
        contexts += [ARC_PROMPT.format(question=example["question"])] * len(choices)
        continuations += [" " + choice for choice in choices]
        sizes.append(len(choices))
        golds.append(example["answerIndex"])
    scores = loglikelihoods(model, tokenizer, contexts, continuations, batch_size)
    lengths = torch.tensor([len(continuation.encode()) for continuation in continuations], dtype=torch.float64)
    normalized = scores / lengths
    correct = correct_normalized = 0
    begin = 0
    for size, gold in zip(sizes, golds):
        end = begin + size
        correct += int(scores[begin:end].argmax()) == gold
        correct_normalized += int(normalized[begin:end].argmax()) == gold
        begin = end
    n = len(golds)
    return {"acc": correct / n, "acc_norm": correct_normalized / n, "n": n}


def calibration_batches(
    tokenizer, text: str, n_samples: int = 128, seq_len: int = 2048, batch_size: int = 4, seed: int = 0
) -> list[torch.Tensor]:
    """Random windows of ``text`` as batches of token ids, for calibration."""
    ids = torch.tensor(tokenizer(text, add_special_tokens=False)["input_ids"], dtype=torch.long)
    starts = torch.randint(0, ids.numel() - seq_len, (n_samples,), generator=torch.Generator().manual_seed(seed))
    samples = torch.stack([ids[start : start + seq_len] for start in starts.tolist()])
    return list(samples.split(batch_size))


def wikitext2(split: str = "test", data_dir=None) -> str:
    """WikiText-2 raw as one string.  Reads ``data_dir`` if it holds a prepared copy, else the Hugging Face Hub."""
    rows = load_examples("wikitext-2-raw", split, data_dir)
    return "\n\n".join(row["text"] for row in rows)


def _path(data_dir, name: str, split: str) -> Path | None:
    if data_dir is None:
        return None
    path = Path(data_dir) / f"{name}.{split}.jsonl"
    return path if path.exists() else None


def load_examples(name: str, split: str, data_dir=None) -> list[dict]:
    """Rows of an evaluation set by name, from a prepared ``data_dir`` or the Hub."""
    prepared = _path(data_dir, name, split)
    if prepared is not None:
        return [json.loads(line) for line in prepared.read_text().splitlines() if line.strip()]
    return _from_hub(name, split)


def _from_hub(name: str, split: str) -> list[dict]:
    from datasets import load_dataset

    if name == "wikitext-2-raw":
        return list(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split))
    if name == "arc-easy":
        rows = []
        for row in load_dataset("allenai/ai2_arc", "ARC-Easy", split=split):
            labels = list(row["choices"]["label"])
            rows.append(
                {
                    "question": row["question"],
                    "choices": list(row["choices"]["text"]),
                    "answerIndex": labels.index(row["answerKey"]),
                }
            )
        return rows
    raise ValueError(f"unknown evaluation set {name!r}")


def prepare_data(data_dir) -> list[Path]:
    """Download the evaluation sets and write them as JSONL, for machines without network access."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, splits in (("wikitext-2-raw", ("test", "train")), ("arc-easy", ("validation", "test"))):
        for split in splits:
            path = data_dir / f"{name}.{split}.jsonl"
            with path.open("w") as file:
                for row in _from_hub(name, split):
                    file.write(json.dumps(row) + "\n")
            written.append(path)
    return written
