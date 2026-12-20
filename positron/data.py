"""Datasets for the demos and tests: small synthetic sets in pure torch, plus MNIST.

The synthetic sets need no download and are deterministic for a given seed.
"""

from __future__ import annotations
import gzip
import math
import struct
import urllib.request
from pathlib import Path

import torch

MNIST_URLS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)


def two_moons(n_samples: int = 2000, noise: float = 0.2, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Two interleaving half circles; returns ``(points (n, 2), labels (n,))``."""
    generator = torch.Generator().manual_seed(seed)
    t = torch.rand((n_samples + 1) // 2, 1, generator=generator) * torch.pi
    outer = torch.cat([torch.cos(t), torch.sin(t)], dim=1)
    inner = torch.cat([1 - torch.cos(t), 1 - torch.sin(t)], dim=1) - torch.tensor([0.0, 0.5])
    points = torch.cat([outer, inner])[:n_samples]
    points += noise * torch.randn(points.shape, generator=generator)
    labels = torch.cat([torch.zeros(len(outer)), torch.ones(len(inner))])[:n_samples].long()
    return points, labels


def spirals(
    n_samples: int = 1500, classes: int = 3, noise: float = 0.2, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Swiss-roll spirals, one per class; returns ``(points (n, 2), labels (n,))``."""
    generator = torch.Generator().manual_seed(seed)
    per_class = (n_samples + classes - 1) // classes
    r = torch.linspace(0.05, 1.0, per_class)
    t = r * 3.0 * torch.pi
    base = torch.stack([r * torch.cos(t), r * torch.sin(t)], dim=1)
    points, labels = [], []
    for c in range(classes):
        angle = 2 * math.pi * c / classes
        rotation = torch.tensor([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        points.append(base @ rotation.T)
        labels.append(torch.full((per_class,), c))
    points = torch.cat(points)[:n_samples] + noise * torch.randn(n_samples, 2, generator=generator)
    return points, torch.cat(labels)[:n_samples].long()


def train_test_split(
    x: torch.Tensor, y: torch.Tensor, test_fraction: float = 0.25, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shuffle and split into ``(x_train, y_train, x_test, y_test)``."""
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    cut = int(round(len(x) * (1.0 - test_fraction)))
    train, test = order[:cut], order[cut:]
    return x[train], y[train], x[test], y[test]


def _read_idx(path: Path) -> torch.Tensor:
    """Parse a raw MNIST IDX file: a big-endian header, then uint8 data."""
    data = path.read_bytes()
    (magic,) = struct.unpack(">I", data[:4])
    dtype_code, ndim = magic >> 8, magic & 0xFF
    if dtype_code != 0x08:
        raise ValueError(f"{path.name}: expected uint8 data, got dtype code {dtype_code}")
    dims = struct.unpack(f">{ndim}I", data[4 : 4 + 4 * ndim])
    return torch.frombuffer(bytearray(data[4 + 4 * ndim :]), dtype=torch.uint8).reshape(dims)


def load_mnist(
    root: str = "data", train: bool = True, download: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """MNIST as flat float32 images in [0, 1] and int64 labels; ``(images (n, 784), labels (n,))``.

    The raw IDX files are downloaded on first use and cached under ``root``.
    """
    raw = Path(root) / "MNIST" / "raw"
    split = "train" if train else "t10k"  # the test files are named t10k-*
    files = {"images": f"{split}-images-idx3-ubyte.gz", "labels": f"{split}-labels-idx1-ubyte.gz"}
    paths = {}
    for kind, filename in files.items():
        path = raw / filename.removesuffix(".gz")
        if not path.exists():
            archive = raw / filename
            if not archive.exists():
                if not download:
                    raise FileNotFoundError(f"{archive} is missing (pass download=True to fetch it)")
                raw.mkdir(parents=True, exist_ok=True)
                _download(filename, archive)
            with gzip.open(archive, "rb") as source:
                path.write_bytes(source.read())
        paths[kind] = path
    images = _read_idx(paths["images"]).reshape(-1, 784).to(torch.float32) / 255.0
    return images, _read_idx(paths["labels"]).to(torch.int64)


def _download(filename: str, destination: Path) -> None:
    errors = []
    for base in MNIST_URLS:
        try:
            urllib.request.urlretrieve(base + filename, destination)  # noqa: S310 - fixed https mirrors
            return
        except OSError as error:  # try the next mirror
            errors.append(f"{base}: {error}")
    raise RuntimeError(f"could not download {filename}:\n" + "\n".join(errors))
