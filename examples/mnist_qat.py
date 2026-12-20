"""Quantization-aware training of an MNIST classifier with posit weights.

The usual flow for quantizing a network you already have:

1. train it in float32,
2. swap its layers for posit layers with ``positron.quantize_model``,
3. fine-tune so the weights adapt to posit rounding,
4. store the result and read back what it costs.

    python examples/mnist_qat.py                  # CPU, a couple of minutes
    python examples/mnist_qat.py --device cuda --accumulator float32 --epochs 1
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout without installing

import positron as pt


def build_float_model(hidden: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Flatten()]
    width = 784
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU()]
        width = size
    layers.append(nn.Linear(width, 10))
    return nn.Sequential(*layers)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=2, help="epochs per stage")
    parser.add_argument("--hidden", default="128,64")
    parser.add_argument("--weight-format", default="posit8")
    parser.add_argument("--activation-format", default="posit8", help="or float32 to quantize weights only")
    parser.add_argument("--accumulator", choices=("float32", "float64"), default="float64")
    parser.add_argument("--group-size", type=int, help="one weight scale per this many inputs (default: per channel)")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out", default="mnist-posit.pnn")
    args = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device(args.device)
    train = pt.data.load_mnist(args.data_root, train=True)
    test = pt.data.load_mnist(args.data_root, train=False)
    x_train = train[0].to(device)
    y_train = train[1].to(device)
    x_test, y_test = test[0].to(device), test[1].to(device)
    hidden = tuple(int(size) for size in args.hidden.split(","))

    def stage(name: str, model: nn.Module, epochs: int) -> None:
        started = time.time()
        history = pt.fit(model, x_train, y_train, epochs=epochs, lr=1e-3, device=device, seed=0)
        accuracy = pt.accuracy(model, x_test, y_test)
        parameters = sum(p.numel() for p in model.parameters())
        print(
            f"{name:<34} test accuracy {accuracy:.4f}   "
            f"loss {history[0]['loss']:.4f} -> {history[-1]['loss']:.4f}   {time.time() - started:5.1f}s"
        )

    print(f"MNIST, MLP {'-'.join(map(str, hidden))}, {args.epochs} epochs per stage, {device}")
    model = build_float_model(hidden).to(device)
    stage("1. float32", model, args.epochs)

    config = pt.PositConfig(
        weight=pt.parse_format(args.weight_format),
        activation=pt.parse_format(args.activation_format),
        accumulator=args.accumulator,
        group_size=args.group_size,
    )
    model = pt.quantize_model(model, config)  # in place: the float weights carry over
    before = pt.accuracy(model, x_test, y_test)
    print(f"{'2. converted, no fine-tuning yet':<34} test accuracy {before:.4f}")
    stage(f"3. fine-tuned as {args.weight_format}", model, args.epochs)

    size = pt.save(model, args.out, meta={"dataset": "MNIST", "test_accuracy": pt.accuracy(model, x_test, y_test)})
    float32_size = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"\nsaved {args.out}: {size} bytes for {float32_size / size:.2f}x fewer bytes than the float32 weights")
    print()
    print(pt.describe_file(args.out).to_table())

    # a freshly built float model takes over the stored weights, no posit code needed to run it
    restored = pt.load(build_float_model(hidden).to(device), args.out)
    print(f"\nfloat model loaded from the file:      test accuracy {pt.accuracy(restored, x_test, y_test):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
