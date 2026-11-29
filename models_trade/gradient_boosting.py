"""Gradient-boosted decision trees (LightGBM) on the engineered feature table.

Why trees: the signals interact. "Almost there" matters more for a country that is diversifying fast;
a new LNG exporter matters more for importers that are adding suppliers. A logistic regression can only
add the signals up; boosted trees learn such interactions and thresholds. Albora et al. (2023, Scientific
Reports) found boosted trees clearly ahead of relatedness-density baselines for predicting new exports.

Training: one row per candidate pair and training label year. The number of trees (early stopping) and
the tree size are chosen on the validation years; refits reuse that choice.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from Lib.evaluation import summarize_ranking_metrics
from Lib.rca_panel import RcaPanelView
from Lib.shared_types import CandidatePairs, LabeledCandidates, UpdatePolicy
from models_trade.history_features import FeatureTable

BASE_PARAMETERS = {
    "objective": "binary",
    "metric": "average_precision",
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
}
# Small trees with many samples per leaf vs. larger trees: chosen on the validation years
DEFAULT_PARAMETER_GRID = (
    {"num_leaves": 15, "min_child_samples": 200},
    {"num_leaves": 63, "min_child_samples": 50},
    # strongly regularized: heavier L2 on leaf values, smaller steps (more, weaker trees)
    {"num_leaves": 15, "min_child_samples": 200, "lambda_l2": 10.0, "learning_rate": 0.02},
)
SMALL_DATA_PARAMETER_GRID = (  # Task 3: a few hundred positives per product
    {"num_leaves": 7, "min_child_samples": 30},
    {"num_leaves": 15, "min_child_samples": 15},
    {"num_leaves": 7, "min_child_samples": 50, "lambda_l2": 10.0, "learning_rate": 0.02},
)
DIRECTION_FORCING_CHOICES = ("never", "validate", "always")


def with_direction_forcing(parameter_grid: Sequence[dict], monotone_constraints: Sequence[int], direction_forcing: str) -> list[dict]:
    """The tree settings to try, without and/or with "direction forcing".

    Direction forcing = LightGBM monotone constraints: for a feature marked -1 the trees may only lower the score as the
    feature grows, whatever the other features are (e.g. a complete ban can never make a link more likely), so a handful
    of odd examples cannot teach the opposite. "validate" tries every setting both ways and the validation years decide;
    "always" / "never" use only one way. Without any marked feature the grid is unchanged.
    """
    if direction_forcing not in DIRECTION_FORCING_CHOICES:
        raise ValueError(f"direction_forcing must be one of {DIRECTION_FORCING_CHOICES}.")
    grid = [dict(parameters) for parameters in parameter_grid]
    if direction_forcing == "never" or not any(monotone_constraints):
        return grid
    forced = [{**parameters, "monotone_constraints": list(monotone_constraints), "monotone_constraints_method": "intermediate"}
              for parameters in grid]
    return forced if direction_forcing == "always" else grid + forced


def readable_parameters(parameters: dict) -> dict:
    """Tree settings for result tables: the long constraint list becomes a yes / no column."""
    shown = {key: value for key, value in parameters.items() if key not in ("monotone_constraints", "monotone_constraints_method")}
    shown["directions_forced"] = "monotone_constraints" in parameters
    return shown


class GradientBoostingRanker:
    def __init__(
        self,
        feature_table: FeatureTable,
        parameter_grid: Sequence[dict] = DEFAULT_PARAMETER_GRID,
        selection_metric: str = "mean_row_average_precision",
        top_k: int = 10,
        maximum_rounds: int = 2000,
        early_stopping_rounds: int = 100,
        recency_half_life_years: float = 3.0,
        random_seed: int = 0,
        name: str = "gradient_boosting",
        direction_forcing: str = "never",
    ) -> None:
        self.feature_table = feature_table
        self.direction_forcing = direction_forcing
        self.parameter_grid = with_direction_forcing(parameter_grid, feature_table.monotone_constraints(), direction_forcing)
        self.selection_metric = selection_metric
        self.top_k = top_k
        self.maximum_rounds = maximum_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self.recency_half_life_years = recency_half_life_years
        self.random_seed = random_seed
        self.name = name

        self.booster = None
        self.selected_parameters: Optional[dict] = None
        self.selected_round_count: Optional[int] = None
        self.validation_table: Optional[pd.DataFrame] = None
        self._training_sets: list[LabeledCandidates] = []
        self._latest_panel_view: Optional[RcaPanelView] = None
        self._pending_update_policy: Optional[UpdatePolicy] = None

    # ----- ExportRecommender interface -----

    def fit(
        self,
        panel_view: RcaPanelView,
        training_sets: Sequence[LabeledCandidates],
        validation_sets: Sequence[LabeledCandidates] = (),
    ) -> None:
        """With validation sets: choose tree size and number of trees. Without: refit with that choice."""
        self._training_sets = list(training_sets)
        self._latest_panel_view = panel_view
        self._pending_update_policy = None
        features, labels = self._stack_training_sets()
        if validation_sets:
            self._select_on_validation(features, labels, panel_view, validation_sets)
        else:
            if self.selected_parameters is None:
                raise ValueError("Fit with validation sets first so the tree settings can be chosen.")
            self.booster = self._train(features, labels, self.selected_parameters, self.selected_round_count)

    def update(self, revealed_set: LabeledCandidates, panel_view: RcaPanelView, update_policy: UpdatePolicy) -> None:
        """Remember the revealed year; the refit happens once, right before the next forecast (lazy)."""
        if update_policy == "frozen":
            return
        self._training_sets.append(revealed_set)
        self._latest_panel_view = panel_view
        self._pending_update_policy = update_policy

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        if self._pending_update_policy is not None:
            self._refit(use_recency_weights=self._pending_update_policy == "adaptive")
        return self.booster.predict(self.feature_table.features(candidates, panel_view))

    def feature_importance_table(self) -> pd.DataFrame:
        """Share of the total split gain per feature (which signals the trees rely on)."""
        gains = self.booster.feature_importance(importance_type="gain")
        return pd.DataFrame(
            {"feature": self.feature_table.feature_names, "gain_share": gains / max(gains.sum(), 1e-12)}
        ).sort_values("gain_share", ascending=False, ignore_index=True)

    # ----- training internals -----

    def _stack_training_sets(self, use_recency_weights: bool = False):
        features = np.vstack(
            [self.feature_table.features(labeled_set.candidates, self._latest_panel_view) for labeled_set in self._training_sets]
        )
        labels = np.concatenate([labeled_set.labels for labeled_set in self._training_sets]).astype(np.float32)
        if not use_recency_weights:
            return features, labels
        newest_label_year = max(labeled_set.label_year for labeled_set in self._training_sets)
        sample_weights = np.concatenate(
            [
                np.full(len(labeled_set.labels), 0.5 ** ((newest_label_year - labeled_set.label_year) / self.recency_half_life_years))
                for labeled_set in self._training_sets
            ]
        )
        return features, labels, sample_weights

    def _select_on_validation(self, features, labels, panel_view, validation_sets) -> None:
        # Validation features use data up to each validation origin year (never later)
        validation_features = [
            self.feature_table.features(labeled_set.candidates, panel_view.panel.up_to(labeled_set.origin_year))
            for labeled_set in validation_sets
        ]
        validation_data = (np.vstack(validation_features), np.concatenate([labeled_set.labels for labeled_set in validation_sets]))

        rows, best = [], None
        for parameters in self.parameter_grid:
            booster = self._train(features, labels, parameters, self.maximum_rounds, validation_data=validation_data)
            round_count = booster.best_iteration if booster.best_iteration > 0 else booster.current_iteration()
            metric = float(np.mean([
                summarize_ranking_metrics(
                    labeled_set.labels,
                    booster.predict(set_features, num_iteration=round_count),
                    labeled_set.candidates.country_indices,
                    self.top_k,
                )[self.selection_metric]
                for labeled_set, set_features in zip(validation_sets, validation_features)
            ]))
            rows.append({**readable_parameters(parameters), "rounds": round_count, self.selection_metric: metric})
            if best is None or np.nan_to_num(metric, nan=-1.0) > np.nan_to_num(best[0], nan=-1.0):
                best = (metric, parameters, round_count, booster)
        _, self.selected_parameters, self.selected_round_count, self.booster = best
        self.validation_table = pd.DataFrame(rows)

    def _refit(self, use_recency_weights: bool) -> None:
        if use_recency_weights:
            features, labels, sample_weights = self._stack_training_sets(use_recency_weights=True)
        else:
            (features, labels), sample_weights = self._stack_training_sets(), None
        self.booster = self._train(features, labels, self.selected_parameters, self.selected_round_count, sample_weights)
        self._pending_update_policy = None

    def _train(self, features, labels, parameters, round_count, sample_weights=None, validation_data=None):
        import lightgbm

        all_parameters = {**BASE_PARAMETERS, **parameters, "seed": self.random_seed}
        training_data = lightgbm.Dataset(
            features, labels, weight=sample_weights, feature_name=list(self.feature_table.feature_names), free_raw_data=True
        )
        if validation_data is None:
            return lightgbm.train(all_parameters, training_data, num_boost_round=round_count)
        validation_dataset = lightgbm.Dataset(validation_data[0], validation_data[1].astype(np.float32), reference=training_data)
        return lightgbm.train(
            all_parameters,
            training_data,
            num_boost_round=round_count,
            valid_sets=[validation_dataset],
            callbacks=[lightgbm.early_stopping(self.early_stopping_rounds, verbose=False)],
        )
