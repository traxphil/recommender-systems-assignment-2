"""Engineered features for the gradient-boosted model (the same code serves both tasks).

Rows = countries (Task 1) or exporters (Task 3); columns = products (Task 1) or importers (Task 3);
"RCA" = link strength (flow / $1m) in Task 3. Every component only reads years up to the candidates'
origin year, through the look-ahead-guarded panel view.

Why these features: the logistic combiner only saw one number per signal. Lasting new exports and links
depend on the pair's own trajectory (was it exported before? is it growing?), on how dynamic the row is
(a country that added many products recently keeps adding), and on how the column is moving (is the world
market for the product growing? is the importer adding suppliers?).
"""
from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np
import pandas as pd

from Lib.rca_panel import COMPETITIVE_EXPORT_RCA_THRESHOLD, LookAheadError, RcaPanelView
from Lib.shared_types import CandidatePairs, StatelessRecommender
from models_trade.product_space_density import ProductSpaceDensity

RCA_CLIP = 100.0
PAST_PEAK_LOOKBACK_YEARS = 15
TREND_YEARS = 3
LATENT_FACTOR_RANK = 20
EARTH_RADIUS_KM = 6371.0


def clipped_log_rca(rca_values: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(rca_values, 0.0, RCA_CLIP))


def log_millions(values: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(values, 0.0) / 1e6)


class FeatureComponent(Protocol):
    feature_names: list[str]

    def compute(self, candidates: CandidatePairs, origin_view: RcaPanelView) -> np.ndarray:
        """Array of shape (candidates, len(feature_names))."""


class ScoreFeature:
    """One column: the score of a memory-based model or network signal."""

    def __init__(self, model: StatelessRecommender) -> None:
        self.model = model
        self.feature_names = [model.name]

    def compute(self, candidates: CandidatePairs, origin_view: RcaPanelView) -> np.ndarray:
        return np.asarray(self.model.score(candidates, origin_view), dtype=np.float64)[:, None]


class PairHistoryFeatures:
    """The pair's own trajectory, its product-space density now and three years ago, and a latent-factor affinity."""

    feature_names = [
        "rca_now",
        "rca_one_year_ago",
        "rca_two_years_ago",
        "log_value_now",
        "log_value_change_two_years",
        "past_peak_rca",
        "years_since_competitive",
        "density_now",
        "density_change_three_years",
        "latent_factor_affinity",
    ]

    def compute(self, candidates: CandidatePairs, origin_view: RcaPanelView) -> np.ndarray:
        origin_year = candidates.origin_year
        first_year = origin_view.first_year
        pairs = (candidates.country_indices, candidates.product_indices)

        def clamped(year: int) -> int:
            return max(year, first_year)

        rca_now = origin_view.rca(origin_year)[pairs]
        rca_one_year_ago = origin_view.rca(clamped(origin_year - 1))[pairs]
        rca_two_years_ago = origin_view.rca(clamped(origin_year - 2))[pairs]
        log_value_now = log_millions(origin_view.export_values(origin_year)[pairs])
        log_value_before = log_millions(origin_view.export_values(clamped(origin_year - 2))[pairs])

        # Re-entries are common: a product exported competitively ten years ago is easier to win back
        past_peak = np.zeros(len(candidates))
        years_since_competitive = np.full(len(candidates), float(PAST_PEAK_LOOKBACK_YEARS + 1))
        is_found = np.zeros(len(candidates), dtype=bool)
        for year in range(origin_year - 1, clamped(origin_year - PAST_PEAK_LOOKBACK_YEARS) - 1, -1):  # newest first
            past_rca = origin_view.rca(year)[pairs]
            past_peak = np.maximum(past_peak, past_rca)
            newly_found = (past_rca >= COMPETITIVE_EXPORT_RCA_THRESHOLD) & ~is_found
            years_since_competitive[newly_found] = origin_year - year
            is_found |= newly_found

        # Product-space density and whether the country is moving towards the product
        density_model = ProductSpaceDensity("proximity")
        density_now = density_model.score(candidates, origin_view)
        earlier_year = clamped(origin_year - TREND_YEARS)
        earlier_candidates = CandidatePairs(earlier_year, candidates.country_indices, candidates.product_indices)
        density_before = density_model.score(earlier_candidates, origin_view.up_to(earlier_year))

        # Latent factors (truncated SVD of today's export matrix, book ch. 5): which products "fit" the country
        competitive_now = origin_view.exports_competitively(origin_year).astype(np.float64)
        rank = min(LATENT_FACTOR_RANK, min(competitive_now.shape) - 1)
        left_vectors, singular_values, right_vectors = np.linalg.svd(competitive_now, full_matrices=False)
        reconstruction = (left_vectors[:, :rank] * singular_values[:rank]) @ right_vectors[:rank]

        return np.column_stack(
            [
                clipped_log_rca(rca_now),
                clipped_log_rca(rca_one_year_ago),
                clipped_log_rca(rca_two_years_ago),
                log_value_now,
                log_value_now - log_value_before,
                clipped_log_rca(past_peak),
                years_since_competitive,
                density_now,
                density_now - density_before,
                reconstruction[pairs],
            ]
        )


class RowColumnFeatures:
    """Size, growth, breadth and recent dynamism of the row (country / exporter) and the column (product / importer)."""

    feature_names = [
        "row_log_total",
        "row_growth_three_years",
        "row_log_diversity",
        "row_recent_additions",
        "column_log_total",
        "column_growth_three_years",
        "column_log_ubiquity",
        "column_recent_additions",
    ]

    def compute(self, candidates: CandidatePairs, origin_view: RcaPanelView) -> np.ndarray:
        origin_year = candidates.origin_year
        earlier_year = max(origin_year - TREND_YEARS, origin_view.first_year)
        values_now = origin_view.export_values(origin_year)
        values_before = origin_view.export_values(earlier_year)
        competitive_now = origin_view.exports_competitively(origin_year)
        competitive_before = origin_view.exports_competitively(earlier_year)
        recently_added = competitive_now & ~competitive_before

        columns = []
        for axis, indices in ((1, candidates.country_indices), (0, candidates.product_indices)):
            total_now = log_millions(values_now.sum(axis=axis))
            total_before = log_millions(values_before.sum(axis=axis))
            columns += [
                total_now[indices],
                (total_now - total_before)[indices],
                np.log1p(competitive_now.sum(axis=axis))[indices],
                np.log1p(recently_added.sum(axis=axis))[indices],
            ]
        return np.column_stack(columns)


class PairGeography:
    """Task 3 only: distance between exporter and importer, shared land border, same subregion (gravity-model inputs)."""

    feature_names = ["log_distance_km", "shares_land_border", "same_subregion"]
    # Directions settled by the gravity literature (Head & Mayer 2014); used only by models that force directions
    monotone_directions = {"log_distance_km": -1, "shares_land_border": 1}

    def __init__(self, country_codes: np.ndarray, country_metadata: pd.DataFrame, land_borders: np.ndarray) -> None:
        metadata = country_metadata.set_index("country_code").reindex(list(country_codes))
        latitudes = np.radians(metadata["latitude"].to_numpy(dtype=float))
        longitudes = np.radians(metadata["longitude"].to_numpy(dtype=float))
        # Haversine distance between country centroids (NaN where a centroid is unknown; trees handle NaN)
        half_chord = (
            np.sin((latitudes[:, None] - latitudes[None, :]) / 2) ** 2
            + np.cos(latitudes[:, None]) * np.cos(latitudes[None, :]) * np.sin((longitudes[:, None] - longitudes[None, :]) / 2) ** 2
        )
        self.log_distance = np.log1p(2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(half_chord, 0.0, 1.0))))
        self.land_borders = land_borders.astype(np.float64)
        subregions = metadata["subregion"].fillna("").to_numpy()
        self.same_subregion = ((subregions[:, None] == subregions[None, :]) & (subregions[:, None] != "")).astype(np.float64)

    def compute(self, candidates: CandidatePairs, origin_view: RcaPanelView) -> np.ndarray:
        pairs = (candidates.country_indices, candidates.product_indices)
        return np.column_stack([self.log_distance[pairs], self.land_borders[pairs], self.same_subregion[pairs]])


class RelatedProductLinks(StatelessRecommender):
    """Task 3: how much the exporter already sells the *other* selected products to the importer (log $m).

    An exporter that ships crude oil to a country already has the contracts, ports and relationships
    that make an LNG link more likely.
    """

    name = "related_product_links"

    def __init__(self, other_flow_values: np.ndarray, first_year: int) -> None:
        """`other_flow_values`: years x exporters x importers, flows of the other product groups (USD)."""
        self.other_flow_values = other_flow_values
        self.first_year = first_year

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        if candidates.origin_year > panel_view.latest_year:
            raise LookAheadError(f"Requested {candidates.origin_year}, but the view ends in {panel_view.latest_year}.")
        flows = self.other_flow_values[candidates.origin_year - self.first_year]
        return log_millions(flows[candidates.country_indices, candidates.product_indices])


class FeatureTable:
    """All features per origin year, computed once (float32) and shared by every model that uses them.

    Candidates are fixed per origin year, so the cache key is the origin year. Copies of a model
    (one per update policy in the walk-forward) share the table: its contents never change.
    """

    def __init__(self, components: Sequence[FeatureComponent]) -> None:
        self.components = list(components)
        self.feature_names = [name for component in self.components for name in component.feature_names]
        self._features_by_origin_year: dict[int, np.ndarray] = {}

    def __deepcopy__(self, memo: dict) -> "FeatureTable":
        return self

    def clear_cache(self) -> None:
        """Free the cached features (e.g. once a product's models are done)."""
        self._features_by_origin_year.clear()

    def monotone_constraints(self) -> list[int]:
        """Per feature: -1 / +1 where a component declares that the score may only fall / rise with it, else 0
        (LightGBM monotone constraints, used by the trees that try "direction forcing")."""
        return [
            int(getattr(component, "monotone_directions", {}).get(name, 0))
            for component in self.components
            for name in component.feature_names
        ]

    def features(self, candidates: CandidatePairs, panel_view: RcaPanelView, keep_in_cache: bool = True) -> np.ndarray:
        """`keep_in_cache=False` for tables that are only used once (extra products of the pooled link model)."""
        cached_features = self._features_by_origin_year.get(candidates.origin_year)
        if cached_features is not None and len(cached_features) == len(candidates):
            return cached_features
        origin_view = panel_view.up_to(candidates.origin_year)
        features = np.column_stack([component.compute(candidates, origin_view) for component in self.components])
        features = features.astype(np.float32)
        if keep_in_cache:
            self._features_by_origin_year[candidates.origin_year] = features
        return features
