"""Directed relatedness learned from past appearances (the idea of the "Eco Space", O'Clery, Yildirim & Hausmann 2021).

The product space (Hidalgo et al. 2007) is symmetric: two products are related when countries export them together.
But capabilities flow one way: knowing how to export cotton yarn helps a country start exporting T-shirts more than
the other way round. O'Clery et al. build a directed network from *which products a country exported before a new
product appeared*, and its density predicts new exports better than the product-space density (AUC 0.74 vs 0.66 in
their out-of-sample test, 0.83 with country and product fixed effects).

This model learns the direction from the panel itself, with a simpler estimator than theirs:
    among country-years where p was clearly absent (RCA < 0.5) and q was exported (RCA >= 1),
    how often did p appear (RCA >= 1) three years later, compared with p's overall appearance rate?
    weight_qp = max(log(lift_qp), 0), smoothed towards no lift for rarely observed pairs
    density_cp = sum_q M_cq weight_qp / sum_q weight_qp
Only appearances that were complete by the forecast year are used (origin + 3 <= forecast year), so the score is
leak-free. A lenient appearance (RCA >= 1, one year) is used to estimate the weights because it is far more common
than the target (RCA >= 2 for two years) and gives more stable estimates.

Source: O'Clery, Yildirim, Hausmann (2021), "Productive Ecosystems and the arrow of development", Nature
Communications 12, 1479.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from Lib.rca_panel import COMPETITIVE_EXPORT_RCA_THRESHOLD, RcaPanelView
from Lib.shared_types import CandidatePairs, StatelessRecommender

ABSENT_RCA = 0.5
SMOOTHING_COUNT = 20.0  # pseudo-observations at the product's overall appearance rate
CACHED_YEARS = 6


class DirectedAppearanceDensity(StatelessRecommender):
    name = "appearance_density"

    def __init__(self, horizon_years: int = 3, lookback_years: int = 12) -> None:
        self.horizon_years = horizon_years
        self.lookback_years = lookback_years
        self._weights_by_year: dict[tuple[int, int], np.ndarray] = {}

    def __deepcopy__(self, memo: dict) -> "DirectedAppearanceDensity":
        return self  # stateless apart from a cache of values that never change

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        weights = self.directed_weights(panel_view, candidates.origin_year)
        if weights is None:  # no appearance completed yet (forecasts made before 1998)
            return np.full(len(candidates), np.nan)
        exports_competitively = panel_view.exports_competitively(candidates.origin_year).astype(np.float32)
        total_weight = weights.sum(axis=0)[None, :]
        related = exports_competitively @ weights  # countries x products
        density = np.divide(related, total_weight, out=np.zeros_like(related), where=total_weight > 0)
        return density[candidates.country_indices, candidates.product_indices].astype(np.float64)

    def directed_weights(self, panel_view: RcaPanelView, year: int) -> Optional[np.ndarray]:
        """products x products weights [q, p] from appearances completed by `year` (None if there are none)."""
        key = (id(panel_view.panel), year)
        if key in self._weights_by_year:
            return self._weights_by_year[key]
        last_origin = year - self.horizon_years
        first_origin = max(panel_view.first_year, last_origin - self.lookback_years + 1)
        if last_origin < panel_view.first_year:
            return None
        product_count = panel_view.product_count
        exported_and_absent = np.zeros((product_count, product_count), dtype=np.float64)  # q exported, p absent
        exported_and_appeared = np.zeros((product_count, product_count), dtype=np.float64)
        absent_total = np.zeros(product_count)
        appeared_total = np.zeros(product_count)
        for origin in range(first_origin, last_origin + 1):
            rca_then = panel_view.rca(origin)
            exported = (rca_then >= COMPETITIVE_EXPORT_RCA_THRESHOLD).astype(np.float32)
            absent = rca_then < ABSENT_RCA
            appeared = absent & (panel_view.rca(origin + self.horizon_years) >= COMPETITIVE_EXPORT_RCA_THRESHOLD)
            exported_and_absent += exported.T @ absent.astype(np.float32)
            exported_and_appeared += exported.T @ appeared.astype(np.float32)
            absent_total += absent.sum(axis=0)
            appeared_total += appeared.sum(axis=0)

        overall_rate = np.divide(appeared_total, absent_total, out=np.zeros(product_count), where=absent_total > 0)
        smoothed_rate = (exported_and_appeared + SMOOTHING_COUNT * overall_rate[None, :]) / (exported_and_absent + SMOOTHING_COUNT)
        with np.errstate(divide="ignore", invalid="ignore"):
            lift = smoothed_rate / overall_rate[None, :]
        weights = np.maximum(np.log(np.where(np.isfinite(lift) & (lift > 0), lift, 1.0)), 0.0).astype(np.float32)
        np.fill_diagonal(weights, 0.0)

        if len(self._weights_by_year) >= CACHED_YEARS:
            self._weights_by_year.pop(next(iter(self._weights_by_year)))
        self._weights_by_year[key] = weights
        return weights
