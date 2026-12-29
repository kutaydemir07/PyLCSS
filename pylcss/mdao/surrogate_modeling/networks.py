# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Networks from a list of layers or from the user's PyTorch class.

This module needs PyTorch. Surrogate files find its classes through
``custom_architecture``, so both names have to stay.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import inspect
import math
from typing import Any

import torch
import torch.nn as nn

LINEAR_ACTIVATIONS = ("none", "identity", "linear")
ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "swish": nn.SiLU,
    "mish": nn.Mish,
    "tanh": nn.Tanh,
    "leaky_relu": nn.LeakyReLU,
    "leakyrelu": nn.LeakyReLU,
    "elu": nn.ELU,
    "sigmoid": nn.Sigmoid,
    "logistic": nn.Sigmoid,
    **dict.fromkeys(LINEAR_ACTIVATIONS, nn.Identity),
}


class FourierFeatureEmbedding(nn.Module):
    """Random Fourier features; for the user's own code, and for earlier files."""

    def __init__(
        self, in_features: int, num_features: int = 32, scale: float = 1.0
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_features = num_features
        # Fixed random projection matrix B ~ N(0, scale^2)
        B = torch.randn(in_features, num_features) * scale
        self.register_buffer("B", B)
        self.out_features = num_features * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = 2.0 * math.pi * torch.matmul(x, self.B)
        return torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)


class ResidualBlock(nn.Module):
    """Two layers whose result is added to their input."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        activation: str = "gelu",
        dropout: float = 0.0,
        use_norm: bool = True,
    ) -> None:
        super().__init__()
        hidden = hidden_dim or dim
        self.linear1 = nn.Linear(dim, hidden)
        self.linear2 = nn.Linear(hidden, dim)
        self.norm1 = nn.LayerNorm(dim) if use_norm else nn.Identity()
        self.norm2 = nn.LayerNorm(hidden) if use_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.act = _activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.norm1(x)
        out = self.act(self.linear1(out))
        out = self.dropout(out)
        out = self.norm2(out)
        out = self.linear2(out)
        out = self.dropout(out)
        return residual + out


def _activation(name: str) -> nn.Module:
    if name.lower() not in ACTIVATIONS:
        raise ValueError(f"Unknown activation {name!r}.")
    return ACTIVATIONS[name.lower()]()


class CustomNeuralNet(nn.Module):
    """Neural network built from a list of layers."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        spec: dict[str, Any],
    ) -> None:
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError("Input and output widths must be positive.")
        self.in_features = in_features
        self.out_features = out_features

        layers: list[nn.Module] = []
        width = in_features
        for item in spec.get("layers", []):
            added, width = _layers_of(item, width)
            layers += added
        # An activation at the end would limit the values that the network can reach.
        last = layers[-1] if layers else None
        if not isinstance(last, nn.Linear) or width != out_features:
            layers.append(nn.Linear(width, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _layers_of(item: Mapping[str, Any], width: int) -> tuple[list[nn.Module], int]:
    """Return the modules of one row of the layer list, and the width after them."""
    kind = str(item.get("type", "")).lower()
    dropout = float(item.get("dropout", 0.0))
    if kind == "linear":
        units = int(item.get("units", 64))
        modules = [nn.Linear(width, units)]
        # Networks of the first versions list activation and dropout as own rows.
        activation = str(item.get("activation", "none"))
        if activation.lower() not in LINEAR_ACTIVATIONS:
            modules.append(_activation(activation))
        if dropout:
            modules.append(nn.Dropout(dropout))
        return modules, units
    if kind == "resblock":
        units = int(item.get("units", width))
        block = ResidualBlock(units, units, str(item.get("activation", "gelu")), dropout)
        return [block] if units == width else [nn.Linear(width, units), block], units
    if kind == "activation":
        return [_activation(str(item.get("activation", "relu")))], width
    if kind == "layernorm":
        return [nn.LayerNorm(width)], width
    if kind == "batchnorm":
        return [nn.BatchNorm1d(width)], width
    if kind == "dropout":
        return [nn.Dropout(float(item.get("rate", item.get("dropout", 0.1))))], width
    raise ValueError(f"Unknown layer type {kind!r}.")


@contextmanager
def prediction_mode(network: nn.Module) -> Iterator[None]:
    """Switch off what only the training needs, such as dropout and gradients."""
    states = [(module, module.training) for module in network.modules()]
    network.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for module, training in states:
            module.training = training


def compile_custom_code(
    code_string: str, in_features: int, out_features: int
) -> nn.Module:
    """Run the user's code and return its network, after a check that it fits the data."""
    scope: dict[str, Any] = {
        "__name__": "_pylcss_custom_architecture",
        "torch": torch,
        "nn": nn,
        "math": math,
        "FourierFeatureEmbedding": FourierFeatureEmbedding,
        "ResidualBlock": ResidualBlock,
    }
    exec(code_string, scope)
    classes = [
        value
        for value in scope.values()
        if isinstance(value, type)
        and issubclass(value, nn.Module)
        and value.__module__ == scope["__name__"]
    ]
    if not classes:
        raise ValueError(
            "The code must define a subclass of torch.nn.Module, for example class "
            "CustomSurrogate(nn.Module)"
        )
    # The parts of a network are defined before the network itself.
    problem: Exception | None = None
    for network_class in reversed(classes):
        try:
            return _checked_network(network_class, in_features, out_features)
        except Exception as exc:
            problem = problem or exc
    raise problem


def _checked_network(
    network_class: type[nn.Module], in_features: int, out_features: int
) -> nn.Module:
    try:
        inspect.signature(network_class).bind(in_features, out_features)
    except TypeError:
        network = network_class()
    else:
        network = network_class(in_features, out_features)
    with prediction_mode(network):
        result = network(torch.randn(2, in_features))
    if not isinstance(result, torch.Tensor) or result.shape != (2, out_features):
        raise ValueError(
            f"Model must return shape (2, {out_features}); got "
            f"{getattr(result, 'shape', None)}."
        )
    if not torch.isfinite(result).all():
        raise ValueError("The model returned values that are not finite.")
    if not any(parameter.requires_grad for parameter in network.parameters()):
        raise ValueError("The network has no trainable parameters.")
    return network


__all__ = [
    "ACTIVATIONS",
    "LINEAR_ACTIVATIONS",
    "CustomNeuralNet",
    "FourierFeatureEmbedding",
    "ResidualBlock",
    "compile_custom_code",
    "prediction_mode",
]
