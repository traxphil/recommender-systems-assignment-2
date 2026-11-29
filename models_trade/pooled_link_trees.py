"""Section 2: one gradient-boosted tree model trained on the new trade links of many products.

Why: a single product has a few hundred new links to learn from, too few for a large model (bigger models only
overfit, as the per-product ensembles showed). Links in other products follow the same mechanics: gravity, existing
relationships, sanctions, exporters expanding capacity. So the trees learn from new links in ~30 products at once
(the five studied products plus related ones, config.pooled_training_product_groups) and are then used for each of
the five. Every feature is relative to the product's own link floor, and product context features (market size,
growth, number of links) let the trees tell products apart.

Training data: every positive plus a random 10% of the negatives of every product and check year (the negatives
are very similar to each other; ranking quality barely changes, memory drops tenfold). Probabilities are calibrated
afterwards on each product's full validation years, so the sampling does not bias them.

One trained model is shared by the five products and by every walk-forward copy: a model trained on check years up
to Y is trained once and reused (cache keyed by Y and the update policy).
"""
from __future__ import annotations

import copy
import zlib
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from Lib.candidates import build_labeled_sets
from Lib.evaluation import summarize_ranking_metrics
from Lib.rca_panel import RcaPanel, RcaPanelView
from Lib.shared_types import CandidatePairs, LabeledCandidates, UpdatePolicy
from models_trade.gradient_boosting import BASE_PARAMETERS, readable_parameters, with_direction_forcing
from models_trade.history_features import FeatureTable

POOLED_MODEL_NAME = "pooled_link_trees"
# Larger trees than the per-product models: tens of thousands of positives instead of a few hundred
POOLED_PARAMETER_GRID = (
    {"num_leaves": 31, "min_child_samples": 100},
    {"num_leaves": 127, "min_child_samples": 200},
)


@dataclass
class _SharedTrainingState:
    """Everything the copies of the model share: sampled training rows and the trained boosters."""

    rows: dict = field(default_factory=dict)  # (product, check year) -> (features, labels)
    boosters: dict = field(default_factory=dict)  # (newest check year, recency weighted) -> booster
    selected_parameters: Optional[dict] = None
    selected_round_count: Optional[int] = None
    validation_table: Optional[pd.DataFrame] = None


class PooledLinkTrees:
    def __init__(
        self,
        link_panels: dict[str, RcaPanel],
        feature_tables: dict[str, FeatureTable],
        target_products: Sequence[str],
        horizon_years: int,
        persistence_years: int,
        first_label_year: int,
        negative_sample_rate: float = 0.1,
        parameter_grid: Sequence[dict] = POOLED_PARAMETER_GRID,
        selection_metric: str = "global_average_precision",
        top_k: int = 10,
        maximum_rounds: int = 3000,
        early_stopping_rounds: int = 100,
        recency_half_life_years: float = 3.0,
        random_seed: int = 0,
        name: str = POOLED_MODEL_NAME,
        direction_forcing: str = "never",
    ) -> None:
        feature_name_sets = {tuple(table.feature_names) for table in feature_tables.values()}
        if len(feature_name_sets) != 1:
            raise ValueError("Every product needs the same feature columns to be pooled.")
        self.link_panels = link_panels
        self.feature_tables = feature_tables
        self.target_products = list(target_products)
        self.feature_names = list(next(iter(feature_name_sets)))
        self.horizon_years = horizon_years
        self.persistence_years = persistence_years
        self.first_label_year = first_label_year
        self.negative_sample_rate = negative_sample_rate
        self.direction_forcing = direction_forcing
        self.parameter_grid = with_direction_forcing(
            parameter_grid, next(iter(feature_tables.values())).monotone_constraints(), direction_forcing
        )
        self.selection_metric = selection_metric
        self.top_k = top_k
        self.maximum_rounds = maximum_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self.recency_half_life_years = recency_half_life_years
        self.random_seed = random_seed
        self.name = name
        self._product_by_panel = {id(panel): product for product, panel in link_panels.items()}
        self.shared = _SharedTrainingState()
        self._booster_key: Optional[tuple[int, bool]] = None  # which shared booster this copy uses
        self._pending_key: Optional[tuple[int, bool]] = None

    def __deepcopy__(self, memo: dict) -> "PooledLinkTrees":
        # Copies share the panels, feature tables and trained boosters; each keeps its own pointer to a booster
        return copy.copy(self)

    @property
    def product_count(self) -> int:
        return len(self.link_panels)

    def setting_text(self) -> str:
        parameters = self.shared.selected_parameters or {}
        text = (f"{self.product_count} products, leaves={parameters.get('num_leaves')}, "
                f"min_leaf={parameters.get('min_child_samples')}, trees={self.shared.selected_round_count}")
        if self.direction_forcing != "never":
            text += ", directions " + ("forced" if "monotone_constraints" in parameters else "free")
        return text

    # ----- ExportRecommender interface -----

    def fit(
        self,
        panel_view: RcaPanelView,
        training_sets: Sequence[LabeledCandidates],
        validation_sets: Sequence[LabeledCandidates] = (),
    ) -> None:
        """Train on every product's check years up to the newest one in `training_sets` (once; later calls reuse it)."""
        newest_label_year = max(labeled_set.label_year for labeled_set in training_sets)
        if self.shared.selected_parameters is None:
            if not validation_sets:
                raise ValueError("Fit with validation sets first so the tree settings can be chosen.")
            self._select_on_validation(newest_label_year, [labeled_set.label_year for labeled_set in validation_sets])
        self._booster_key = (newest_label_year, False)
        self._pending_key = None
        self._ensure_booster(self._booster_key)

    def update(self, revealed_set: LabeledCandidates, panel_view: RcaPanelView, update_policy: UpdatePolicy) -> None:
        """Every outcome up to the decision year is known; the model is (re)trained right before the next forecast."""
        if update_policy == "frozen":
            return
        self._pending_key = (panel_view.latest_year, update_policy == "adaptive")

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        if self._pending_key is not None:
            self._booster_key, self._pending_key = self._pending_key, None
            self._ensure_booster(self._booster_key)
        product = self._product_by_panel[id(panel_view.panel)]
        features = self.feature_tables[product].features(candidates, panel_view)
        return self.shared.boosters[self._booster_key].predict(features)

    def feature_importance_table(self) -> pd.DataFrame:
        gains = self.shared.boosters[self._booster_key].feature_importance(importance_type="gain")
        return pd.DataFrame(
            {"feature": self.feature_names, "gain_share": gains / max(gains.sum(), 1e-12)}
        ).sort_values("gain_share", ascending=False, ignore_index=True)

    # ----- training internals -----

    def _rows(self, product: str, label_year: int) -> tuple[np.ndarray, np.ndarray]:
        """Sampled training rows of one product and check year (all positives, a share of the negatives)."""
        key = (product, label_year)
        if key not in self.shared.rows:
            panel = self.link_panels[product]
            labeled_set = build_labeled_sets(
                panel, [label_year], self.horizon_years, panel.link_floor_usd, self.persistence_years, success_threshold=1.0
            )[0]
            features = self.feature_tables[product].features(
                labeled_set.candidates, panel.up_to(label_year), keep_in_cache=product in self.target_products
            )
            random_generator = np.random.default_rng(zlib.crc32(f"{product}-{label_year}".encode()) + self.random_seed)
            is_kept = labeled_set.labels | (random_generator.random(len(labeled_set.labels)) < self.negative_sample_rate)
            self.shared.rows[key] = (features[is_kept].astype(np.float32), labeled_set.labels[is_kept].astype(np.float32))
        return self.shared.rows[key]

    def _stacked_rows(self, label_years: Sequence[int], newest_label_year: int, use_recency_weights: bool):
        features, labels, weights = [], [], []
        for product in self.link_panels:
            for label_year in label_years:
                product_features, product_labels = self._rows(product, label_year)
                features.append(product_features)
                labels.append(product_labels)
                weight = 0.5 ** ((newest_label_year - label_year) / self.recency_half_life_years) if use_recency_weights else 1.0
                weights.append(np.full(len(product_labels), weight, dtype=np.float32))
        return np.vstack(features), np.concatenate(labels), np.concatenate(weights)

    def _training_rows(self, newest_label_year: int, use_recency_weights: bool):
        return self._stacked_rows(range(self.first_label_year, newest_label_year + 1), newest_label_year, use_recency_weights)

    def _select_on_validation(self, newest_label_year: int, validation_label_years: Sequence[int]) -> None:
        """Tree size and number of trees: early stopping on all products' validation rows, choice by the target
        products' ranking quality on their full validation years."""
        features, labels, _ = self._training_rows(newest_label_year, use_recency_weights=False)
        validation_features, validation_labels, _ = self._stacked_rows(validation_label_years, max(validation_label_years), False)
        target_sets = {
            product: build_labeled_sets(self.link_panels[product], validation_label_years, self.horizon_years,
                                        self.link_panels[product].link_floor_usd, self.persistence_years, success_threshold=1.0)
            for product in self.target_products
        }
        rows, best = [], None
        for parameters in self.parameter_grid:
            booster = self._train(features, labels, None, parameters, self.maximum_rounds, (validation_features, validation_labels))
            round_count = booster.best_iteration if booster.best_iteration > 0 else booster.current_iteration()
            metric_values = []
            for product, labeled_sets in target_sets.items():
                panel = self.link_panels[product]
                for labeled_set in labeled_sets:
                    set_features = self.feature_tables[product].features(labeled_set.candidates, panel.up_to(labeled_set.origin_year))
                    metric_values.append(summarize_ranking_metrics(
                        labeled_set.labels, booster.predict(set_features, num_iteration=round_count),
                        labeled_set.candidates.country_indices, self.top_k,
                    )[self.selection_metric])
            metric = float(np.nanmean(metric_values)) if metric_values else float("nan")
            rows.append({**readable_parameters(parameters), "rounds": round_count, self.selection_metric: metric})
            if best is None or np.nan_to_num(metric, nan=-1.0) > np.nan_to_num(best[0], nan=-1.0):
                best = (metric, parameters, round_count, booster)
        _, self.shared.selected_parameters, self.shared.selected_round_count, booster = best
        self.shared.boosters[(newest_label_year, False)] = booster
        self.shared.validation_table = pd.DataFrame(rows)

    def _ensure_booster(self, key: tuple[int, bool]) -> None:
        if key in self.shared.boosters:
            return
        newest_label_year, use_recency_weights = key
        features, labels, weights = self._training_rows(newest_label_year, use_recency_weights)
        print(f"  pooled trees: training on {len(labels):,} rows ({int(labels.sum()):,} new links) up to check year {newest_label_year}")
        self.shared.boosters[key] = self._train(
            features, labels, weights if use_recency_weights else None,
            self.shared.selected_parameters, self.shared.selected_round_count,
        )

    def _train(self, features, labels, sample_weights, parameters, round_count, validation_data=None):
        import lightgbm

        all_parameters = {**BASE_PARAMETERS, **parameters, "seed": self.random_seed}
        training_data = lightgbm.Dataset(features, labels, weight=sample_weights, feature_name=self.feature_names, free_raw_data=True)
        if validation_data is None:
            return lightgbm.train(all_parameters, training_data, num_boost_round=round_count)
        validation_dataset = lightgbm.Dataset(validation_data[0], validation_data[1], reference=training_data)
        return lightgbm.train(
            all_parameters, training_data, num_boost_round=round_count, valid_sets=[validation_dataset],
            callbacks=[lightgbm.early_stopping(self.early_stopping_rounds, verbose=False)],
        )
