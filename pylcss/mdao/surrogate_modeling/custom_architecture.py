# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Train the network that the user defined, as a list of layers or as a PyTorch class."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

from .contracts import FloatArray, LossCallback, Metrics, ProgressCallback, StopFlag
from .domain import TrainingDomain
from .metrics import (
    evaluate_predictions,
    format_prediction,
    format_uncertainty,
    prediction_features,
    split_test_rows,
    weakest_output,
)

# Surrogate files of earlier versions look for the layers in this module.
from .networks import (
    CustomNeuralNet,
    FourierFeatureEmbedding,
    ResidualBlock,
    compile_custom_code,
    prediction_mode,
)
from .output_model import cross_validation_folds

_OPTIMIZERS: dict[str, Callable[..., torch.optim.Optimizer]] = {
    "AdamW": torch.optim.AdamW,
    "Adam": torch.optim.Adam,
    "SGD": lambda parameters, **rates: torch.optim.SGD(parameters, momentum=0.9, **rates),
    "RMSprop": torch.optim.RMSprop,
}
_LOWEST_RATE = 1e-6  # at the last epoch


@dataclass(frozen=True)
class NetworkTraining:
    """How to train; the defaults did best on six engineering functions."""

    optimizer: str = "AdamW"
    learning_rate: float = 0.003
    weight_decay: float = 1e-4
    epochs: int = 1000
    batch_size: int = 32
    patience: int = 100  # epochs without an improvement

    def __post_init__(self) -> None:
        if self.optimizer not in _OPTIMIZERS:
            raise ValueError(f"Unknown optimizer {self.optimizer!r}.")
        if not (np.isfinite(self.learning_rate) and self.learning_rate > 0):
            raise ValueError("The learning rate must be positive.")
        if not (np.isfinite(self.weight_decay) and self.weight_decay >= 0):
            raise ValueError("The weight decay cannot be negative.")
        if min(self.epochs, self.batch_size, self.patience) < 1:
            raise ValueError("Epochs, batch size and patience must be at least 1.")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> NetworkTraining:
        """Read the settings of the page; others in ``config`` are left alone."""
        kinds = {item.name: type(item.default) for item in fields(cls)}
        return cls(**{name: kind(config[name]) for name, kind in kinds.items() if name in config})


class CustomArchitectureModel:
    """Networks of one architecture; the prediction is their mean.

    Each network left out another part of the samples. How far they disagree shows how
    uncertain the prediction is, see Lakshminarayanan, Pritzel and Blundell, "Simple and
    scalable predictive uncertainty estimation using deep ensembles" (2017).
    """

    # Files of earlier versions may lack each of these.
    domain: TrainingDomain | None = None
    r2: float | None = None  # of the output that is predicted worst

    def __init__(
        self,
        networks: list[nn.Module],
        scaler_x: StandardScaler,
        scaler_y: StandardScaler,
        custom_code: str | None = None,
        domain: TrainingDomain | None = None,
    ) -> None:
        self.networks = networks
        self.scaler_x = scaler_x
        self.scaler_y = scaler_y
        self.custom_code = custom_code
        self.domain = domain

    def predict(self, X: np.ndarray, return_std: bool = False) -> Any:
        """Predict one design or a batch, on request with standard deviations.

        These are NaN for a single network, as in files of earlier versions.
        """
        features, single = prediction_features(X)
        if self.domain is not None:
            self.domain.check(features)
        scaled = torch.as_tensor(self.scaler_x.transform(features), dtype=torch.float32)
        members = np.stack([_run(network, scaled) for network in self.networks])
        mean = format_prediction(
            self.scaler_y.inverse_transform(members.mean(axis=0)), single=single
        )
        if not return_std:
            return mean
        if len(members) == 1:
            return mean, np.full_like(mean, np.nan)
        std = members.std(axis=0, ddof=1) * self.scaler_y.scale_
        return mean, format_uncertainty(std, single=single)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        if self.custom_code:  # its class exists only after its code has run
            state["_weights"] = [network.state_dict() for network in state.pop("networks")]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Earlier versions trained one network.
        network, earlier_weights = state.pop("model", None), state.pop("_network_state", None)
        if network is not None:
            state["networks"] = [network.cpu()]
        weights = state.pop("_weights", [earlier_weights] if earlier_weights else [])
        self.__dict__.update(state)
        if weights:
            self.networks = []
        for part in weights:
            network = compile_custom_code(
                self.custom_code, self.scaler_x.n_features_in_, self.scaler_y.n_features_in_
            )
            network.load_state_dict(part)
            self.networks.append(network)


def train_network(
    X: np.ndarray,
    y: np.ndarray,
    config: Mapping[str, Any],
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    callback: ProgressCallback | None = None,
    stop_flag: StopFlag | None = None,
    loss_callback: LossCallback | None = None,
) -> tuple[CustomArchitectureModel, Metrics]:
    """Train one network per fold of a cross-validation.

    A network stops when the error of its fold is lowest. The same errors tell the
    accuracy if there are no test samples. On six engineering functions they were a bit
    larger than the real error with 60 samples or more, because the mean of all networks
    is better than each of them.
    """
    X, y, test = split_test_rows(X, y, X_test, y_test)
    settings = NetworkTraining.from_config(config)
    code = str(config.get("custom_code", "")) if _is_code(config) else None
    scaler_x, scaler_y = StandardScaler().fit(X), StandardScaler().fit(y)
    inputs = torch.as_tensor(scaler_x.transform(X), dtype=torch.float32)
    outputs = torch.as_tensor(scaler_y.transform(y), dtype=torch.float32)

    folds = cross_validation_folds(X)
    networks = []
    left_out = np.empty_like(y)
    for number, (kept, held) in enumerate(folds):

        def on_epoch(epoch: int, loss: float, held_loss: float, done: bool) -> None:
            if stop_flag and stop_flag():
                raise RuntimeError("The training was stopped.")
            if loss_callback and (done or epoch % 5 == 0):
                loss_callback(
                    {"network": number, "epoch": epoch, "train": loss, "val": held_loss}
                )
            if callback and epoch % 25 == 0:
                share = (number + epoch / settings.epochs) / len(folds)
                callback(
                    int(100 * share),
                    f"Network {number + 1} of {len(folds)}, epoch {epoch + 1}",
                )

        torch.manual_seed(number)
        network = _new_network(config, code, X.shape[1], y.shape[1])
        _fit(
            network,
            (inputs[kept], outputs[kept]),
            (inputs[held], outputs[held]),
            settings,
            on_epoch,
        )
        networks.append(network)
        left_out[held] = scaler_y.inverse_transform(_run(network, inputs[held]))

    model = CustomArchitectureModel(
        networks, scaler_x, scaler_y, code, TrainingDomain.from_config(X, config)
    )
    names = config.get("output_names", ())
    if test is None:
        actual, source = y, "cross-validation"
        metrics = evaluate_predictions(y, left_out, output_names=names)
    else:
        (features, actual), source = test, "holdout"
        predicted, std = model.predict(features, return_std=True)
        metrics = evaluate_predictions(actual, predicted, std, output_names=names)
    metrics.update({"evaluation_source": source, "evaluation_samples": len(actual)})
    model.r2 = weakest_output(metrics)["R2"]
    return model, metrics


def _is_code(config: Mapping[str, Any]) -> bool:
    mode = str(config.get("custom_arch_mode", "visual")).lower()
    if mode not in ("visual", "code"):
        raise ValueError(f"Unknown architecture mode {mode!r}.")
    return mode == "code"


def _new_network(
    config: Mapping[str, Any], code: str | None, inputs: int, outputs: int
) -> nn.Module:
    if code is not None:
        return compile_custom_code(code, inputs, outputs)
    return CustomNeuralNet(inputs, outputs, config.get("custom_spec", {}))


def _run(network: nn.Module, inputs: torch.Tensor) -> FloatArray:
    with prediction_mode(network):
        return network(inputs).numpy().astype(np.float64)


def _fit(
    network: nn.Module,
    data: tuple[torch.Tensor, torch.Tensor],
    held: tuple[torch.Tensor, torch.Tensor],
    settings: NetworkTraining,
    on_epoch: Callable[[int, float, float, bool], None],
) -> None:
    """Train, and keep the weights of the epoch with the smallest error on ``held``."""
    inputs, outputs = data
    loss_of = nn.MSELoss()
    optimizer = _OPTIMIZERS[settings.optimizer](
        network.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings.epochs, eta_min=min(_LOWEST_RATE, settings.learning_rate)
    )
    norms = [part for part in network.modules() if isinstance(part, nn.BatchNorm1d)]
    best, best_weights, waited = np.inf, None, 0
    for epoch in range(settings.epochs):
        network.train()
        total = 0.0
        for rows in torch.randperm(len(inputs)).split(settings.batch_size):
            for norm in norms:  # one row has no variance to learn from
                norm.train(len(rows) > 1)
            optimizer.zero_grad()
            loss = loss_of(network(inputs[rows]), outputs[rows])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(rows)
        schedule.step()
        with prediction_mode(network):
            held_loss = float(loss_of(network(held[0]), held[1]))
        if not np.isfinite([total, held_loss]).all():
            raise RuntimeError(
                f"The loss is not finite at epoch {epoch + 1}. Lower the learning rate."
            )
        if held_loss < best:
            best, waited = held_loss, 0
            best_weights = {name: part.clone() for name, part in network.state_dict().items()}
        else:
            waited += 1
        done = waited == settings.patience or epoch + 1 == settings.epochs
        on_epoch(epoch, total / len(inputs), held_loss, done)
        if done:
            break
    network.load_state_dict(best_weights)
    network.eval()


__all__ = [
    "CustomArchitectureModel",
    "CustomNeuralNet",
    "FourierFeatureEmbedding",
    "NetworkTraining",
    "ResidualBlock",
    "compile_custom_code",
    "train_network",
]
