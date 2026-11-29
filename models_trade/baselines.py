"""Two trivial baselines every other model has to beat."""
from __future__ import annotations

import numpy as np

from Lib.candidates import ABSENCE_LOOKBACK_YEARS, ABSENCE_RCA_THRESHOLD
from Lib.rca_panel import COMPETITIVE_EXPORT_RCA_THRESHOLD, RcaPanelView
from Lib.shared_types import CandidatePairs, StatelessRecommender


class AlmostThereBaseline(StatelessRecommender):
    """Score = the country's highest RCA in the product over the absence window.

    Every candidate is below 0.5, but 0.45 still means much more than 0.01:
    products a country already exports a little are the obvious next ones.
    """

    name = "almost_there"

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        window_first_year = candidates.origin_year - ABSENCE_LOOKBACK_YEARS + 1
        highest_recent_rca = panel_view.rca_window(window_first_year, candidates.origin_year).max(axis=0)
        return highest_recent_rca[candidates.country_indices, candidates.product_indices]


class GlobalTrendBaseline(StatelessRecommender):
    """Score = how often the product recently "appeared" in countries that did not export it (popularity).

    Appearance rate per product over the last `trend_window_years` transitions:
        countries going from RCA < 0.5 to RCA >= 1 in one year / countries with RCA < 0.5 the year before,
    with additive smoothing so rarely observed products do not get extreme rates.
    The score is the same for every country, so it only ranks products.
    """

    def __init__(self, trend_window_years: int = 5, smoothing_pseudo_count: float = 1.0) -> None:
        self.trend_window_years = trend_window_years
        self.smoothing_pseudo_count = smoothing_pseudo_count
        self.name = "global_trend"

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        origin_year = candidates.origin_year
        first_transition_year = max(panel_view.first_year + 1, origin_year - self.trend_window_years + 1)

        appearance_counts = np.zeros(panel_view.product_count)
        countries_at_risk = np.zeros(panel_view.product_count)
        for transition_year in range(first_transition_year, origin_year + 1):
            was_absent = panel_view.rca(transition_year - 1) < ABSENCE_RCA_THRESHOLD
            appeared = was_absent & (panel_view.rca(transition_year) >= COMPETITIVE_EXPORT_RCA_THRESHOLD)
            countries_at_risk += was_absent.sum(axis=0)
            appearance_counts += appeared.sum(axis=0)

        appearance_rate = (appearance_counts + self.smoothing_pseudo_count) / (
            countries_at_risk + 2 * self.smoothing_pseudo_count
        )
        return appearance_rate[candidates.product_indices]
