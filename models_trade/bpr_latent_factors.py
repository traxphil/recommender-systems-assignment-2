"""Latent factor model trained with Bayesian Personalized Ranking (course book ch. 5, Rendle et al. 2009).

Countries are "users", products are "items", and "exports the product competitively (RCA >= 1)"
is the implicit feedback. A product the country does not export yet but whose embedding fits the
country's embedding well is a product the country "looks like it should" export.

Training reconstructs the current export matrix; early stopping uses the actual task
(mean per-country AUC on validation appearances), so the embeddings stop before they overfit.
Regularization: L2 on the country and product factors and the product biases (Rendle et al. 2009); its strength
is chosen on the validation years together with the number of factors (main.py).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as torch_functional

from Lib.evaluation import mean_row_auc
from Lib.rca_panel import RcaPanelView
from Lib.shared_types import CandidatePairs, LabeledCandidates, UpdatePolicy
from Lib.torch_training import TrainingHistory, resolve_device, train_network


class BprNetwork(torch.nn.Module):
    """score(country, product) = product bias + country factors . product factors"""

    def __init__(self, country_count: int, product_count: int, factor_count: int) -> None:
        super().__init__()
        self.country_factors = torch.nn.Embedding(country_count, factor_count)
        self.product_factors = torch.nn.Embedding(product_count, factor_count)
        self.product_biases = torch.nn.Embedding(product_count, 1)
        torch.nn.init.normal_(self.country_factors.weight, std=0.01)
        torch.nn.init.normal_(self.product_factors.weight, std=0.01)
        torch.nn.init.zeros_(self.product_biases.weight)

    def forward(self, country_indices: torch.Tensor, product_indices: torch.Tensor) -> torch.Tensor:
        interaction = (self.country_factors(country_indices) * self.product_factors(product_indices)).sum(dim=-1)
        return self.product_biases(product_indices).squeeze(-1) + interaction


class BprLatentFactorModel:
    def __init__(
        self,
        factor_count: int = 32,
        learning_rate: float = 0.01,
        regularization_strength: float = 1e-4,
        batch_size: int = 4096,
        max_epochs: int = 300,
        patience: int = 15,
        adaptive_update_fraction: float = 0.25,
        device: str = "cpu",
        random_seed: int = 0,
    ) -> None:
        self.factor_count = factor_count
        self.learning_rate = learning_rate
        self.regularization_strength = regularization_strength
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.adaptive_update_fraction = adaptive_update_fraction
        self.device = resolve_device(device)
        self.random_seed = random_seed
        self.name = "bpr_latent_factors"

        self.network: Optional[BprNetwork] = None
        self.selected_epoch_count: Optional[int] = None  # set by early stopping, reused for refits
        self.early_stopping_history: Optional[TrainingHistory] = None
        self._random_generator = np.random.default_rng(random_seed)

    # ----- ExportRecommender interface -----

    def fit(
        self,
        panel_view: RcaPanelView,
        training_sets: Sequence[LabeledCandidates],
        validation_sets: Sequence[LabeledCandidates] = (),
    ) -> None:
        """Train fresh embeddings on the export matrix of the latest visible year.

        With validation sets: early stopping on validation appearances, remembering the best epoch count.
        Without: train for the remembered epoch count (final refit before testing, "refit" updates).
        `training_sets` is unused: BPR learns from the export matrix, not from appearance labels.
        """
        torch.manual_seed(self.random_seed)
        self.network = BprNetwork(panel_view.country_count, panel_view.product_count, self.factor_count).to(self.device)
        current_exports = panel_view.exports_competitively(panel_view.latest_year)

        if validation_sets:
            history = self._train(current_exports, lambda: self._validation_score(validation_sets), None)
            self.selected_epoch_count = history.best_epoch_count
            self.early_stopping_history = history
        else:
            if self.selected_epoch_count is None:
                raise ValueError("Fit with validation sets first so the number of epochs can be chosen.")
            self._train(current_exports, None, self.selected_epoch_count)

    def update(self, revealed_set: LabeledCandidates, panel_view: RcaPanelView, update_policy: UpdatePolicy) -> None:
        """frozen: nothing; refit: fresh embeddings on the newest year; adaptive: warm start for a few epochs."""
        if update_policy == "frozen":
            return
        if update_policy == "refit":
            self.fit(panel_view, training_sets=())
            return
        update_epoch_count = max(1, round(self.selected_epoch_count * self.adaptive_update_fraction))
        self._train(panel_view.exports_competitively(panel_view.latest_year), None, update_epoch_count)

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        """Embeddings only: the panel view is not needed once the model is trained."""
        return self._score_pairs(candidates)

    # ----- training internals -----

    def _train(self, current_exports: np.ndarray, compute_validation_score, fixed_epoch_count) -> TrainingHistory:
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.learning_rate)
        positive_country_indices, positive_product_indices = np.nonzero(current_exports)

        def run_one_epoch() -> float:
            shuffled_positions = self._random_generator.permutation(len(positive_country_indices))
            summed_loss = 0.0
            for batch_start in range(0, len(shuffled_positions), self.batch_size):
                batch_positions = shuffled_positions[batch_start : batch_start + self.batch_size]
                batch_countries = positive_country_indices[batch_positions]
                batch_positive_products = positive_product_indices[batch_positions]
                batch_negative_products = self._sample_unexported_products(current_exports, batch_countries)

                country_tensor = torch.as_tensor(batch_countries, device=self.device)
                positive_tensor = torch.as_tensor(batch_positive_products, device=self.device)
                negative_tensor = torch.as_tensor(batch_negative_products, device=self.device)

                # BPR: exported products should score higher than unexported ones for the same country
                score_difference = self.network(country_tensor, positive_tensor) - self.network(country_tensor, negative_tensor)
                ranking_loss = -torch_functional.logsigmoid(score_difference).mean()
                regularization = self.regularization_strength * (
                    self.network.country_factors(country_tensor).pow(2).sum(dim=-1)
                    + self.network.product_factors(positive_tensor).pow(2).sum(dim=-1)
                    + self.network.product_factors(negative_tensor).pow(2).sum(dim=-1)
                    + self.network.product_biases(positive_tensor).pow(2).squeeze(-1)
                    + self.network.product_biases(negative_tensor).pow(2).squeeze(-1)
                ).mean()
                loss = ranking_loss + regularization

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                summed_loss += loss.item() * len(batch_positions)
            return summed_loss / max(len(shuffled_positions), 1)

        return train_network(
            self.network,
            run_one_epoch,
            compute_validation_score=compute_validation_score,
            max_epochs=self.max_epochs,
            patience=self.patience,
            fixed_epoch_count=fixed_epoch_count,
        )

    def _sample_unexported_products(self, current_exports: np.ndarray, country_indices: np.ndarray) -> np.ndarray:
        """One random product per row that the country does not export (resampling collisions)."""
        sampled_products = self._random_generator.integers(0, current_exports.shape[1], size=len(country_indices))
        for _ in range(50):
            is_exported = current_exports[country_indices, sampled_products]
            if not is_exported.any():
                break
            sampled_products[is_exported] = self._random_generator.integers(
                0, current_exports.shape[1], size=int(is_exported.sum())
            )
        return sampled_products

    def _score_pairs(self, candidates: CandidatePairs) -> np.ndarray:
        self.network.eval()
        with torch.no_grad():
            country_tensor = torch.as_tensor(candidates.country_indices, device=self.device)
            product_tensor = torch.as_tensor(candidates.product_indices, device=self.device)
            return self.network(country_tensor, product_tensor).cpu().numpy()

    def _validation_score(self, validation_sets: Sequence[LabeledCandidates]) -> float:
        """Mean per-row AUC across the validation label years."""
        return float(
            np.mean(
                [
                    mean_row_auc(
                        labeled_set.labels,
                        self._score_pairs(labeled_set.candidates),
                        labeled_set.candidates.country_indices,
                    )
                    for labeled_set in validation_sets
                ]
            )
        )
