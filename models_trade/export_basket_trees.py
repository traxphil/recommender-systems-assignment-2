"""Boosted trees per product on the country's whole export basket (Albora et al. 2023, Fessina et al. 2024).

Albora, Pietronero, Tacchella & Zaccaria (2023, Scientific Reports) set the current benchmark for forecasting new
exports: for every product, a tree model whose inputs are a country's RCA values in all products and whose label is
whether the country exports that product competitively some years later. Two of their findings are used here:
  1. One model per product, trained on *all* countries and years (not only candidates): the trees learn which
     products matter for which product (a supervised relatedness), from the many countries that already export it.
  2. Leaving the forecast country out of the training data gave their best results: with its own rows in the
     training set, a model partly memorises that country's persistence instead of learning what makes a product
     feasible. Here: the countries are split into folds, and a country's candidates are scored by the model trained
     without its fold.
Fessina, Albora, Tacchella & Zaccaria (2024, J. Phys. Complexity) show that compact inputs keep most of the accuracy:
a random forest on 2-digit sectors scored as well as one on all 6-digit products, and a few "explainer" products
carry most of the information. So each product's model sees
    the country's profile over the HS 2-digit chapters (share of each chapter's products it exports with RCA >= 1),
    its RCA in the products most related to the target product (product-space proximity in the training data),
    its export size and diversity,
    optionally the target product's own RCA in the last three years (validation chooses with or without).
Label: the Section 1 target (RCA >= 2 in both of the last two years before the check year, and >= $1m), three years
after the input year, for every country. Settings that were tried are chosen on the validation years.
"""
from __future__ import annotations

import copy
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from Lib.rca_panel import RcaPanelView
from Lib.shared_types import CandidatePairs, LabeledCandidates, UpdatePolicy
from models_trade.history_features import clipped_log_rca, log_millions
from models_trade.product_space_density import product_similarity_matrix

TREE_PARAMETERS = {
    "objective": "binary",
    "num_leaves": 7,
    "learning_rate": 0.1,
    "min_data_in_leaf": 20,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "max_bin": 63,
    "verbosity": -1,
    "num_threads": 1,  # one thread per model; many products are trained in parallel instead
    "force_col_wise": True,
}
MINIMUM_TRAINING_POSITIVES = 5  # fewer: no model for that product / fold, the product's past success rate is used
FALLBACK_SMOOTHING_CANDIDATES = 200.0
OWN_HISTORY_YEARS = 3
FEATURE_BLOCKS = ("sector profile (HS 2-digit)", "country size and diversity", "related products", "own recent RCA")


class ExportBasketTrees:
    name = "export_basket_trees"

    def __init__(
        self,
        horizon_years: int,
        persistence_years: int,
        success_threshold: float,
        minimum_value_usd: float,
        leave_country_out: bool = True,
        use_own_history: bool = True,
        fold_count: int = 3,
        related_product_count: int = 40,
        round_count: int = 60,
        recency_half_life_years: float = 3.0,
        worker_count: Optional[int] = None,
        random_seed: int = 0,
    ) -> None:
        self.horizon_years = horizon_years
        self.persistence_years = persistence_years
        self.success_threshold = success_threshold
        self.minimum_value_usd = minimum_value_usd
        self.leave_country_out = leave_country_out
        self.use_own_history = use_own_history
        self.fold_count = fold_count if leave_country_out else 1
        self.related_product_count = related_product_count
        self.round_count = round_count
        self.recency_half_life_years = recency_half_life_years
        self.worker_count = worker_count or os.cpu_count() or 1
        self.random_seed = random_seed

        self.boosters: dict[tuple[int, int], object] = {}  # (product, fold) -> LightGBM booster
        self.related_products: Optional[np.ndarray] = None  # products x related_product_count
        self.fallback_scores: Optional[np.ndarray] = None  # per product
        self.fold_of_country: Optional[np.ndarray] = None
        self._chapter_of_product: Optional[np.ndarray] = None
        self._training_sets: list[LabeledCandidates] = []
        self._latest_panel_view: Optional[RcaPanelView] = None
        self._pending_update_policy: Optional[UpdatePolicy] = None

    def __deepcopy__(self, memo: dict) -> "ExportBasketTrees":
        """Copies (one per update policy) share the trained boosters; a refit replaces them instead of changing them."""
        duplicate = copy.copy(self)
        duplicate._training_sets = list(self._training_sets)
        return duplicate

    def setting_text(self) -> str:
        training = f"leave-country-out ({self.fold_count} folds)" if self.leave_country_out else "forecast country kept in training"
        inputs = "with own recent RCA" if self.use_own_history else "basket only"
        return f"{training}, {inputs}, {self.related_product_count} related products, {self.round_count} trees per model"

    # ----- ExportRecommender interface -----

    def fit(
        self,
        panel_view: RcaPanelView,
        training_sets: Sequence[LabeledCandidates],
        validation_sets: Sequence[LabeledCandidates] = (),
    ) -> None:
        self._training_sets = list(training_sets)
        self._latest_panel_view = panel_view
        self._pending_update_policy = None
        self._train(use_recency_weights=False)

    def update(self, revealed_set: LabeledCandidates, panel_view: RcaPanelView, update_policy: UpdatePolicy) -> None:
        """Remember the revealed year; the refit happens once, right before the next forecast."""
        if update_policy == "frozen":
            return
        self._training_sets.append(revealed_set)
        self._latest_panel_view = panel_view
        self._pending_update_policy = update_policy

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        if self._pending_update_policy is not None:
            self._train(use_recency_weights=self._pending_update_policy == "adaptive")
            self._pending_update_policy = None
        origin_view = panel_view.up_to(candidates.origin_year)
        shared = self._shared_features(origin_view, candidates.origin_year)
        log_rca_by_year = {
            year: clipped_log_rca(origin_view.rca(year)).astype(np.float32)
            for year in self._input_years([candidates.origin_year], origin_view.first_year)
        }
        scores = np.empty(len(candidates))
        order = np.argsort(candidates.product_indices, kind="stable")
        products, starts = np.unique(candidates.product_indices[order], return_index=True)
        ends = np.append(starts[1:], len(order))
        for product, start, end in zip(products, starts, ends):
            positions = order[start:end]
            countries = candidates.country_indices[positions]
            features = self._product_features(product, shared[countries], [log_rca_by_year], [candidates.origin_year], countries)
            folds = self.fold_of_country[countries]
            for fold in np.unique(folds):
                in_fold = folds == fold
                booster = self.boosters.get((int(product), int(fold)))
                scores[positions[in_fold]] = (
                    booster.predict(features[in_fold]) if booster is not None else self.fallback_scores[product]
                )
        return scores

    def feature_importance_table(self) -> pd.DataFrame:
        """Share of the total split gain per input block, summed over every product's models."""
        gains = dict.fromkeys(FEATURE_BLOCKS, 0.0)
        block_of_column = self._block_of_column()
        for booster in self.boosters.values():
            for block, gain in zip(block_of_column, booster.feature_importance(importance_type="gain")):
                gains[block] += float(gain)
        total = max(sum(gains.values()), 1e-12)
        table = pd.DataFrame({"feature": list(gains), "gain_share": [gain / total for gain in gains.values()]})
        return table[table["feature"].isin(set(block_of_column))].sort_values("gain_share", ascending=False, ignore_index=True)

    # ----- training -----

    def _train(self, use_recency_weights: bool) -> None:
        import lightgbm

        view = self._latest_panel_view
        sets = self._training_sets
        country_count, product_count = view.panel.rca.shape[1:]
        if self.fold_of_country is None or len(self.fold_of_country) != country_count:
            permutation = np.random.default_rng(self.random_seed).permutation(country_count)
            self.fold_of_country = np.empty(country_count, dtype=int)
            self.fold_of_country[permutation] = np.arange(country_count) % self.fold_count

        origin_years = [labeled_set.origin_year for labeled_set in sets]
        label_years = [labeled_set.label_year for labeled_set in sets]
        newest_origin = max(origin_years)
        # Related products: product-space proximity in the newest input year of the training data
        proximity = product_similarity_matrix(view.exports_competitively(newest_origin), "proximity")
        related_count = min(self.related_product_count, product_count - 1)
        self.related_products = np.argsort(-proximity, axis=1)[:, :related_count]
        self.fallback_scores = self._product_success_rates(sets, product_count)

        shared = np.vstack([self._shared_features(view.up_to(origin), origin) for origin in origin_years])
        log_rca_by_year = {
            year: clipped_log_rca(view.rca(year)).astype(np.float32)
            for year in self._input_years(origin_years, view.first_year)
        }
        labels = np.stack([self._success_matrix(view, label_year) for label_year in label_years])  # sets x countries x products
        all_countries = np.tile(np.arange(country_count), len(sets))
        row_folds = self.fold_of_country[all_countries]
        row_weights = None
        if use_recency_weights:
            newest_label_year = max(label_years)
            row_weights = np.repeat(
                [0.5 ** ((newest_label_year - label_year) / self.recency_half_life_years) for label_year in label_years],
                country_count,
            )
        parameters = {**TREE_PARAMETERS, "seed": self.random_seed}

        def train_product(product: int) -> dict[tuple[int, int], object]:
            features = self._product_features(product, shared, [log_rca_by_year] * len(sets), origin_years, all_countries)
            product_labels = labels[:, :, product].reshape(-1).astype(np.float32)
            boosters = {}
            for fold in range(self.fold_count):
                in_training = row_folds != fold if self.leave_country_out else np.ones(len(product_labels), dtype=bool)
                if product_labels[in_training].sum() < MINIMUM_TRAINING_POSITIVES:
                    continue
                dataset = lightgbm.Dataset(
                    features[in_training], product_labels[in_training],
                    weight=None if row_weights is None else row_weights[in_training], free_raw_data=True,
                )
                boosters[(product, fold)] = lightgbm.train(parameters, dataset, num_boost_round=self.round_count)
            return boosters

        new_boosters: dict[tuple[int, int], object] = {}
        with ThreadPoolExecutor(max_workers=self.worker_count) as executor:
            for product_boosters in executor.map(train_product, range(product_count)):
                new_boosters.update(product_boosters)
        self.boosters = new_boosters  # replaced, never changed in place (copies share the old dictionary)

    # ----- features and labels -----

    def _input_years(self, origin_years: Sequence[int], first_panel_year: int) -> list[int]:
        lags = range(OWN_HISTORY_YEARS) if self.use_own_history else range(1)
        return sorted({max(origin - lag, first_panel_year) for origin in origin_years for lag in lags})

    def _shared_features(self, origin_view: RcaPanelView, year: int) -> np.ndarray:
        """countries x (chapters + 2): share of each HS 2-digit chapter exported with RCA >= 1, diversity, size."""
        if self._chapter_of_product is None:
            chapters = np.array([str(code)[:2] for code in origin_view.product_codes])
            self._chapter_of_product = np.unique(chapters, return_inverse=True)[1]
        competitive = origin_view.exports_competitively(year).astype(np.float32)
        chapter_count = int(self._chapter_of_product.max()) + 1
        chapter_membership = np.zeros((len(self._chapter_of_product), chapter_count), dtype=np.float32)
        chapter_membership[np.arange(len(self._chapter_of_product)), self._chapter_of_product] = 1.0
        chapter_shares = (competitive @ chapter_membership) / chapter_membership.sum(axis=0)[None, :]
        diversity = np.log1p(competitive.sum(axis=1))
        size = log_millions(origin_view.export_values(year).sum(axis=1))
        return np.column_stack([chapter_shares, diversity, size]).astype(np.float32)

    def _product_features(
        self,
        product: int,
        shared_rows: np.ndarray,
        log_rca_by_year_per_block: list[dict[int, np.ndarray]],
        origin_years: Sequence[int],
        countries: np.ndarray,
    ) -> np.ndarray:
        """Rows = the blocks of `countries` (one block per origin year, in order); shared features + product features."""
        block_size = len(countries) // len(origin_years)
        related = self.related_products[product]
        columns = [shared_rows]
        related_blocks, own_blocks = [], []
        for block, (origin, log_rca_by_year) in enumerate(zip(origin_years, log_rca_by_year_per_block)):
            block_countries = countries[block * block_size:(block + 1) * block_size]
            related_blocks.append(log_rca_by_year[origin][np.ix_(block_countries, related)])
            if self.use_own_history:
                first_year = min(log_rca_by_year)
                own_blocks.append(np.column_stack([
                    log_rca_by_year[max(origin - lag, first_year)][block_countries, product] for lag in range(OWN_HISTORY_YEARS)
                ]))
        columns.append(np.vstack(related_blocks))
        if self.use_own_history:
            columns.append(np.vstack(own_blocks))
        return np.hstack(columns)

    def _block_of_column(self) -> list[str]:
        chapter_count = int(self._chapter_of_product.max()) + 1
        blocks = [FEATURE_BLOCKS[0]] * chapter_count + [FEATURE_BLOCKS[1]] * 2 + [FEATURE_BLOCKS[2]] * self.related_products.shape[1]
        return blocks + ([FEATURE_BLOCKS[3]] * OWN_HISTORY_YEARS if self.use_own_history else [])

    def _success_matrix(self, view: RcaPanelView, label_year: int) -> np.ndarray:
        """countries x products: the Section 1 target in `label_year`, for every pair (not only candidates)."""
        is_success = view.export_values(label_year) >= self.minimum_value_usd
        for year in range(label_year - self.persistence_years + 1, label_year + 1):
            is_success &= view.rca(year) >= self.success_threshold
        return is_success

    @staticmethod
    def _product_success_rates(sets: Sequence[LabeledCandidates], product_count: int) -> np.ndarray:
        """Each product's past success rate among its candidates (smoothed): the score where no model could be trained."""
        candidates = np.zeros(product_count)
        successes = np.zeros(product_count)
        for labeled_set in sets:
            np.add.at(candidates, labeled_set.candidates.product_indices, 1.0)
            np.add.at(successes, labeled_set.candidates.product_indices, labeled_set.labels.astype(float))
        overall = successes.sum() / max(candidates.sum(), 1.0)
        return (successes + FALLBACK_SMOOTHING_CANDIDATES * overall) / (candidates + FALLBACK_SMOOTHING_CANDIDATES)
