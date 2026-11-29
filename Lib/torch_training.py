"""Generic PyTorch training loop with early stopping and best-state restore."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch


def resolve_device(device: str) -> torch.device:
    """"auto" = the GPU if PyTorch can see one, otherwise the CPU."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass
class TrainingHistory:
    epoch_losses: list[float] = field(default_factory=list)
    validation_scores: list[float] = field(default_factory=list)
    best_epoch_count: int = 0
    best_validation_score: Optional[float] = None


def train_network(
    network: torch.nn.Module,
    run_one_epoch: Callable[[], float],
    compute_validation_score: Optional[Callable[[], float]] = None,
    max_epochs: int = 200,
    patience: int = 10,
    fixed_epoch_count: Optional[int] = None,
    minimum_improvement: float = 1e-4,
) -> TrainingHistory:
    """Train until the validation score stops improving, or for a fixed number of epochs.

    run_one_epoch            : performs one pass over the training data and returns the mean loss
    compute_validation_score : higher is better (e.g. mean per-country AUC); None = no early stopping
    fixed_epoch_count        : used when there is no validation data (final refit, walk-forward updates)
    """
    history = TrainingHistory()

    # Without validation data: train for a fixed number of epochs (chosen earlier by early stopping)
    if compute_validation_score is None:
        if fixed_epoch_count is None:
            raise ValueError("Either a validation score function or a fixed epoch count is required.")
        network.train()
        for _ in range(fixed_epoch_count):
            history.epoch_losses.append(run_one_epoch())
        history.best_epoch_count = fixed_epoch_count
        return history

    # With validation data: keep the best state and stop after `patience` epochs without improvement
    best_state = copy.deepcopy(network.state_dict())
    best_score = float("-inf")
    epochs_without_improvement = 0
    for epoch in range(1, max_epochs + 1):
        network.train()
        history.epoch_losses.append(run_one_epoch())

        network.eval()
        with torch.no_grad():
            validation_score = compute_validation_score()
        history.validation_scores.append(validation_score)

        # NaN = no validation row had both a positive and a negative (possible for sparse Task 3 products)
        if not math.isnan(validation_score) and validation_score > best_score + minimum_improvement:
            best_score = validation_score
            best_state = copy.deepcopy(network.state_dict())
            history.best_epoch_count = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if history.best_epoch_count == 0:
        # The validation score never became defined: keep the last state and its epoch count
        history.best_epoch_count = len(history.epoch_losses)
        return history
    network.load_state_dict(best_state)
    history.best_validation_score = best_score
    return history
