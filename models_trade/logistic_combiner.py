"""Logistic regression that combines the memory-based signals (course book ch. 3).

Trained directly on the task: past candidates and whether they appeared one horizon later.
Features are standardized, so the coefficients show how much each signal matters, and a
drop-one-feature ablation shows what each signal adds on top of the others.

Only memory-based models are used as features: they are computed from data up to each origin year,
so historical training rows never see the future. (BPR scores would need one BPR fit per origin year
to be leak-free, which is why BPR is compared as a separate model instead.)
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from Lib.rca_panel import RcaPanelView
from Lib.shared_types import CandidatePairs, LabeledCandidates, StatelessRecommender, UpdatePolicy

STRUCTURAL_FEATURE_NAMES = ["rca_change_last_two_years", "log_row_diversity", "log_column_ubiquity"]


class CombinerFeatureTable:
    """All candidate features per origin year, computed once and shared by every combiner (tuning, ablation).

    Candidates are fixed per origin year, so the cache key is the origin year.
    """

    def __init__(self, feature_models: Sequence[StatelessRecommender]) -> None:
        self.feature_models = list(feature_models)
        self.feature_names = [model.name for model in self.feature_models] + STRUCTURAL_FEATURE_NAMES
        self._features_by_origin_year: dict[int, np.ndarray] = {}

    def __deepcopy__(self, memo: dict) -> "CombinerFeatureTable":
        """Copies of a combiner (one per update policy) share this table: its features never change."""
        return self

    def features(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        """One row per candidate pair, computed only from data up to the origin year."""
        cached_features = self._features_by_origin_year.get(candidates.origin_year)
        if cached_features is not None and len(cached_features) == len(candidates):
            return cached_features

        origin_view = panel_view.up_to(candidates.origin_year)
        model_scores = [model.score(candidates, origin_view) for model in self.feature_models]
        features = np.column_stack(model_scores + self._structural_features(candidates, origin_view))
        self._features_by_origin_year[candidates.origin_year] = features
        return features

    @staticmethod
    def _structural_features(candidates: CandidatePairs, origin_view: RcaPanelView) -> list[np.ndarray]:
        origin_year = candidates.origin_year
        pair_positions = (candidates.country_indices, candidates.product_indices)

        # Is the pair's RCA (or link strength) rising? (both values are below 0.5 for candidates)
        rca_change = origin_view.rca(origin_year)[pair_positions] - origin_view.rca(origin_year - 2)[pair_positions]

        # Task 1: how many products the country exports / how many countries export the product.
        # Task 3: how many customers the exporter has / how many suppliers the importer has.
        current_links = origin_view.exports_competitively(origin_year)
        row_diversity = np.log1p(current_links.sum(axis=1))[candidates.country_indices]
        column_ubiquity = np.log1p(current_links.sum(axis=0))[candidates.product_indices]
        return [rca_change, row_diversity, column_ubiquity]


class LogisticCombiner:
    def __init__(
        self,
        feature_table: CombinerFeatureTable,
        feature_names: Optional[Sequence[str]] = None,
        regularization_strength: float = 1.0,
        recency_half_life_years: float = 3.0,
        maximum_iterations: int = 2000,
        name: str = "logistic_combiner",
    ) -> None:
        """`feature_names` selects a subset of the table's features (used for the ablation); default = all."""
        self.feature_table = feature_table
        self.feature_names = list(feature_names) if feature_names is not None else list(feature_table.feature_names)
        unknown_features = set(self.feature_names) - set(feature_table.feature_names)
        if unknown_features:
            raise ValueError(f"Unknown features: {sorted(unknown_features)}")
        self._column_positions = [feature_table.feature_names.index(feature) for feature in self.feature_names]
        self.regularization_strength = regularization_strength
        self.recency_half_life_years = recency_half_life_years
        self.maximum_iterations = maximum_iterations
        self.name = name

        self.scaler: Optional[StandardScaler] = None
        self.classifier: Optional[LogisticRegression] = None
        self._training_sets: list[LabeledCandidates] = []
        self._latest_panel_view: Optional[RcaPanelView] = None

    # ----- ExportRecommender interface -----

    def fit(
        self,
        panel_view: RcaPanelView,
        training_sets: Sequence[LabeledCandidates],
        validation_sets: Sequence[LabeledCandidates] = (),
    ) -> None:
        """Fit on all training sets with equal weight."""
        self._training_sets = list(training_sets)
        self._latest_panel_view = panel_view
        self._fit_on_stored_sets(use_recency_weights=False)

    def update(self, revealed_set: LabeledCandidates, panel_view: RcaPanelView, update_policy: UpdatePolicy) -> None:
        """Add the revealed year to the training data and refit (adaptive: newer years weigh more)."""
        if update_policy == "frozen":
            return
        self._training_sets.append(revealed_set)
        self._latest_panel_view = panel_view
        self._fit_on_stored_sets(use_recency_weights=update_policy == "adaptive")

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        features = self._selected_features(candidates, panel_view)
        return self.classifier.decision_function(self.scaler.transform(features))

    # ----- training internals -----

    def _selected_features(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        return self.feature_table.features(candidates, panel_view)[:, self._column_positions]

    def _fit_on_stored_sets(self, use_recency_weights: bool) -> None:
        features = np.vstack(
            [self._selected_features(labeled_set.candidates, self._latest_panel_view) for labeled_set in self._training_sets]
        )
        labels = np.concatenate([labeled_set.labels for labeled_set in self._training_sets])

        sample_weights = None
        if use_recency_weights:
            # Halve a year's weight every `recency_half_life_years` years of age
            newest_label_year = max(labeled_set.label_year for labeled_set in self._training_sets)
            sample_weights = np.concatenate(
                [
                    np.full(
                        len(labeled_set.labels),
                        0.5 ** ((newest_label_year - labeled_set.label_year) / self.recency_half_life_years),
                    )
                    for labeled_set in self._training_sets
                ]
            )

        self.scaler = StandardScaler().fit(features, sample_weight=sample_weights)
        self.classifier = LogisticRegression(
            C=self.regularization_strength,
            class_weight="balanced",
            max_iter=self.maximum_iterations,
        )
        self.classifier.fit(self.scaler.transform(features), labels, sample_weight=sample_weights)

    def coefficient_table(self) -> pd.DataFrame:
        """Standardized coefficients, for the 'which signals matter' slide."""
        return pd.DataFrame({"feature": self.feature_names, "coefficient": self.classifier.coef_[0]})
