"""How often a country's (and a product's) candidates came true in the past: country and product "fixed effects".

O'Clery, Yildirim & Hausmann (2021) found that adding country and product fixed effects to a relatedness density
raised the out-of-sample AUC for new exports from 0.74 to 0.83: some countries diversify much faster than others,
and some products are entered far more often. A fixed effect is a per-country (per-product) intercept; for a
forecaster the leak-free equivalent is the rate observed so far:
    country rate = (new exports of the country in past check years + k x overall rate) / (its candidates + k)
using only check years up to the forecast year (their outcomes are known then), and the target definition itself.
"""
from __future__ import annotations

import numpy as np

from Lib.candidates import ABSENCE_LOOKBACK_YEARS, ABSENCE_RCA_THRESHOLD
from Lib.rca_panel import RcaPanelView
from Lib.shared_types import CandidatePairs

SMOOTHING_CANDIDATES = 200.0  # pseudo-candidates at the overall rate (a country has ~900 candidates per year)


class PastActivationRates:
    feature_names = ["country_past_success_rate", "product_past_success_rate"]

    def __init__(
        self,
        horizon_years: int,
        persistence_years: int,
        success_threshold: float,
        minimum_value_usd: float,
        lookback_check_years: int = 10,
    ) -> None:
        self.horizon_years = horizon_years
        self.persistence_years = persistence_years
        self.success_threshold = success_threshold
        self.minimum_value_usd = minimum_value_usd
        self.lookback_check_years = lookback_check_years
        self._counts_by_check_year: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def __deepcopy__(self, memo: dict) -> "PastActivationRates":
        return self

    def compute(self, candidates: CandidatePairs, origin_view: RcaPanelView) -> np.ndarray:
        origin_year = candidates.origin_year
        first_check_year = origin_view.first_year + ABSENCE_LOOKBACK_YEARS - 1 + self.horizon_years
        check_years = range(max(first_check_year, origin_year - self.lookback_check_years + 1), origin_year + 1)
        if len(check_years) == 0:  # forecasts made before the first outcome is known
            return np.full((len(candidates), 2), np.nan)
        candidate_counts = np.zeros(origin_view.panel.rca.shape[1:])
        success_counts = np.zeros_like(candidate_counts)
        for check_year in check_years:
            year_candidates, year_successes = self._counts(origin_view, check_year)
            candidate_counts += year_candidates
            success_counts += year_successes
        overall_rate = success_counts.sum() / max(candidate_counts.sum(), 1.0)
        columns = []
        for axis, indices in ((1, candidates.country_indices), (0, candidates.product_indices)):
            rate = (success_counts.sum(axis=axis) + SMOOTHING_CANDIDATES * overall_rate) / (candidate_counts.sum(axis=axis) + SMOOTHING_CANDIDATES)
            columns.append(np.log(np.maximum(rate, 1e-6))[indices])
        return np.column_stack(columns)

    def _counts(self, origin_view: RcaPanelView, check_year: int) -> tuple[np.ndarray, np.ndarray]:
        """(candidate, success) 0/1 matrices for one check year; the check year is <= the view's last year."""
        key = (id(origin_view.panel), check_year)
        if key not in self._counts_by_check_year:
            check_view = origin_view.up_to(check_year)
            candidate_origin = check_year - self.horizon_years
            rca_window = check_view.rca_window(candidate_origin - ABSENCE_LOOKBACK_YEARS + 1, candidate_origin)
            is_candidate = (rca_window < ABSENCE_RCA_THRESHOLD).all(axis=0)
            if check_view.allowed_pairs is not None:
                is_candidate &= check_view.allowed_pairs
            is_success = check_view.export_values(check_year) >= self.minimum_value_usd
            for year in range(check_year - self.persistence_years + 1, check_year + 1):
                is_success &= check_view.rca(year) >= self.success_threshold
            self._counts_by_check_year[key] = (is_candidate.astype(np.float32), (is_candidate & is_success).astype(np.float32))
        return self._counts_by_check_year[key]
