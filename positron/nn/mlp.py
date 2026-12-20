"""A small multilayer perceptron: the reference model for demos, the CLI and tests."""

from __future__ import annotations

import torch
from torch import nn

from .config import PositConfig
from .layers import PositLinear

ACTIVATIONS = {
    "relu": nn.functional.relu,
    "tanh": torch.tanh,
    "gelu": nn.functional.gelu,
    "sigmoid": torch.sigmoid,
}


def model_spec(model: nn.Module) -> dict:
    """Architecture description stored in a weight file so the model can be rebuilt."""
    if hasattr(model, "posit_spec"):
        return model.posit_spec()
    return {"type": "unknown", "class": f"{type(model).__module__}.{type(model).__qualname__}"}


def build_model(spec: dict) -> nn.Module:
    """Rebuild a model from its stored description (only MLPs describe themselves fully)."""
    kind = spec.get("type")
    if kind == "mlp":
        return MLP.from_spec(spec)
    raise ValueError(
        f"cannot rebuild a {kind!r} model from its description; construct it in code and pass it to load()"
    )


FLOAT = "float32"  # config sentinel: plain float layers, for baselines


class MLP(nn.Module):
    """Stack of hidden layers with an activation between them (none at the output).

    ``config`` is a :class:`PositConfig` (posit layers) or ``FLOAT`` (plain
    ``nn.Linear`` layers, as an unquantized baseline).
    """

    def __init__(
        self,
        in_dim: int,
        hidden: tuple[int, ...] = (64,),
        out_dim: int = 2,
        activation: str = "relu",
        config: PositConfig | None | str = None,
        normalize: bool = False,
    ) -> None:
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {tuple(ACTIVATIONS)}, got {activation!r}")
        if config is not None and config != FLOAT and not isinstance(config, PositConfig):
            raise TypeError(f"config must be a PositConfig or {FLOAT!r}, got {type(config).__name__}")

        def layer(a: int, b: int) -> nn.Module:
            return nn.Linear(a, b) if config == FLOAT else PositLinear(a, b, config)

        sizes = [in_dim, *hidden, out_dim]
        self.layers = nn.ModuleList(layer(a, b) for a, b in zip(sizes, sizes[1:]))
        self.in_dim, self.hidden, self.out_dim = in_dim, tuple(hidden), out_dim
        self.activation = activation
        self.normalize = normalize
        if normalize:  # standardize the inputs so they land where posits are precise
            self.register_buffer("in_mean", torch.zeros(in_dim))
            self.register_buffer("in_scale", torch.ones(in_dim))

    @property
    def config(self) -> PositConfig | None:
        """The layers' posit settings, or None for a float model."""
        return getattr(self.layers[0], "posit", None)

    @torch.no_grad()
    def fit_normalizer(self, x: torch.Tensor) -> None:
        """Set the input mean and deviation from training data."""
        self.in_mean.copy_(x.mean(dim=0))
        self.in_scale.copy_(x.std(dim=0).clamp_min(1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.normalize:
            x = (x - self.in_mean) / self.in_scale
        activation = ACTIVATIONS[self.activation]
        for layer in self.layers[:-1]:
            x = activation(layer(x))
        return self.layers[-1](x)

    def posit_spec(self) -> dict:
        return {
            "type": "mlp",
            "in_dim": self.in_dim,
            "hidden": list(self.hidden),
            "out_dim": self.out_dim,
            "activation": self.activation,
            "normalize": self.normalize,
            "config": None if self.config is None else self.config.to_spec(),
        }

    @classmethod
    def from_spec(cls, spec: dict) -> "MLP":
        config = spec["config"]
        return cls(
            spec["in_dim"],
            tuple(spec["hidden"]),
            spec["out_dim"],
            spec["activation"],
            FLOAT if config is None else PositConfig.from_spec(config),
            spec["normalize"],
        )
