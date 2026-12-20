"""Command line interface: python -m positron demo | train | inspect."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import torch

from . import data
from .format import parse_format
from .nn import FLOAT, MLP, PositConfig, accuracy, calibrate, describe_file, describe_model, fit, save

DATASETS = ("moons", "spirals", "mnist")
DEFAULT_HIDDEN = {"moons": "64,64", "spirals": "64,32", "mnist": "128,64"}
DEMO_HIDDEN = "128,64"  # a 32-unit net is too small for 4-significant-bit activations to match float32


def _dataset(name: str, seed: int, root: str):
    """``(x_train, y_train, x_test, y_test)`` for one of ``DATASETS``."""
    if name == "mnist":
        x_train, y_train = data.load_mnist(root, train=True)
        x_test, y_test = data.load_mnist(root, train=False)
        return x_train, y_train, x_test, y_test
    if name == "moons":
        x, y = data.two_moons(4000, noise=0.2, seed=seed)
    elif name == "spirals":
        x, y = data.spirals(4500, classes=3, seed=seed)
    else:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    return data.train_test_split(x, y, 0.25, seed)


def _config(args, weight: str, activation: str, gradient: str) -> PositConfig | None:
    weight_format = parse_format(weight)
    if weight_format is None:
        return None
    return PositConfig(
        weight=weight_format,
        activation=parse_format(activation),
        gradient=parse_format(gradient),
        per_channel=not getattr(args, "per_tensor", False),
        accumulator=args.accumulator,
    )


def _train(args, weight: str, activation: str, gradient: str, data: str, dataset=None):
    """Train one model on a dataset; returns the model and its test accuracy."""
    x_train, y_train, x_test, y_test = dataset or _dataset(data, args.seed, args.data_root)
    torch.manual_seed(args.seed)
    config = _config(args, weight, activation, gradient)
    hidden = tuple(int(h) for h in (args.hidden or DEFAULT_HIDDEN[data]).split(",") if h)
    normalize = args.normalize and data != "mnist"
    model = MLP(x_train.shape[1], hidden, int(y_train.max()) + 1, args.nonlinearity, config or FLOAT, normalize)
    if normalize:
        model.fit_normalizer(x_train)
    if config is not None and args.calibrate:
        calibrate(model, x_train)
    fit(
        model,
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        seed=args.seed,
        val=(x_test, y_test),
        verbose=args.verbose,
    )
    device = torch.device(args.device)
    return model, accuracy(model, x_test.to(device), y_test.to(device))


def _stored_bytes(model) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        return save(model, Path(tmp) / "model.pnn")


def _demo(args) -> int:
    dataset = _dataset("moons", args.seed, args.data_root)
    hidden = args.hidden or DEMO_HIDDEN
    print(f"two moons: {len(dataset[0])} training / {len(dataset[2])} test points, MLP {hidden}")
    print()
    rows, posit8_model = [], None
    for label in ("float32", "posit16", "posit8"):
        model, test_accuracy = _train(args, label, label, "float32", "moons", dataset)
        rows.append((label, test_accuracy, _stored_bytes(model)))
        if label == "posit8":
            posit8_model = model
    baseline = rows[0][2]
    print(f"{'weights':<10}{'test accuracy':>14}{'bytes':>8}{'vs float32':>12}")
    for label, test_accuracy, size in rows:
        print(f"{label:<10}{test_accuracy:>14.4f}{size:>8}{size / baseline:>12.3f}")
    print()
    if args.out:
        size = save(posit8_model, args.out, meta={"dataset": "two moons", "test_accuracy": rows[2][1]})
        print(f"saved the posit8 model to {args.out} ({size} bytes)")
        print()
    print(describe_model(posit8_model).to_table())
    return 0


def _train_command(args) -> int:
    model, test_accuracy = _train(args, args.weight_format, args.activation_format, args.gradient_format, args.data)
    print(f"test accuracy {test_accuracy:.4f}")
    print(describe_model(model).to_table())
    if args.out:
        size = save(model, args.out, meta={"dataset": args.data, "test_accuracy": test_accuracy})
        print(f"\nsaved {args.out} ({size} bytes)")
    return 0


def _inspect(args) -> int:
    report = describe_file(args.path)
    print(json.dumps(report.to_dict(), indent=2) if args.json else report.to_table())
    return 0


def _add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", help="comma-separated hidden widths")
    parser.add_argument("--nonlinearity", default="relu", choices=("relu", "tanh", "gelu", "sigmoid"))
    parser.add_argument("--accumulator", choices=("float32", "float64"), default="float64", help="multiply-accumulate dtype; float64 matches the quire")
    parser.add_argument("--calibrate", action="store_true", help="size activation scales from the data before training")
    parser.add_argument("--no-normalize", dest="normalize", action="store_false", help="do not standardize the inputs")
    parser.add_argument("--verbose", action="store_true", help="print a line per epoch")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="positron", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="train float32 vs posit16 vs posit8 on two moons and show the weight report")
    _add_training_arguments(demo)
    demo.add_argument("--data-root", default="data", help="cache directory for downloads")
    demo.add_argument("--out", default="positron-demo.pnn", help="where to save the posit8 model")
    demo.set_defaults(function=_demo, epochs=40, hidden=DEMO_HIDDEN)

    train = commands.add_parser("train", help="train an MLP with posit weights and store them")
    _add_training_arguments(train)
    train.add_argument("--data", choices=DATASETS, default="moons")
    train.add_argument("--data-root", default="data", help="cache directory for downloads")
    train.add_argument("--weight-format", default="posit8", help="posit format of the weights, or float32")
    train.add_argument("--activation-format", default="posit8", help="posit format of the activations, or float32 to disable")
    train.add_argument("--gradient-format", default="float32", help="posit format of the gradients, or float32 to disable")
    train.add_argument("--per-tensor", action="store_true", help="one weight scale per tensor instead of per channel")
    train.add_argument("--out", help="where to save the model (.pnn)")
    train.set_defaults(function=_train_command)

    inspect = commands.add_parser("inspect", help="weight information for a saved model, no model code needed")
    inspect.add_argument("path")
    inspect.add_argument("--json", action="store_true", help="print JSON instead of a table")
    inspect.set_defaults(function=_inspect)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.function(args)
