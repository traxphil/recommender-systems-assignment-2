"""Economic Fitness of countries and Complexity of products (Tacchella et al. 2012), as tree features.

Fitness rewards countries that export many products, and especially products that few others manage to export;
Complexity is high for products exported only by high-fitness countries (a product that a low-fitness country
exports cannot need rare capabilities). The non-linear map, normalised to mean 1 after every step:
    F_c <- sum_p M_cp Q_p
    Q_p <- 1 / sum_c M_cp / F_c
Countries diversify towards products whose complexity matches their fitness, so the gap between the two is
informative, and fitness growth anticipates diversification (Tacchella et al. 2018 use it to forecast GDP).

Sources: Tacchella, Cristelli, Caldarelli, Gabrielli, Pietronero (2012), "A New Metrics for Countries' Fitness and
Products' Complexity", Scientific Reports 2, 723; Tacchella, Mazzilli, Pietronero (2018), Nature Physics 14.
"""
from __future__ import annotations

import numpy as np

from Lib.rca_panel import RcaPanelView
from Lib.shared_types import CandidatePairs

ITERATIONS = 50  # rankings are stable long before; values of the least fit countries keep shrinking towards 0
LOG_FLOOR = 1e-6
TREND_YEARS = 3


def fitness_and_complexity(exports_competitively: np.ndarray, iterations: int = ITERATIONS) -> tuple[np.ndarray, np.ndarray]:
    """(fitness per row, complexity per column) of a 0/1 matrix; NaN for rows / columns without any 1."""
    matrix = exports_competitively.astype(np.float64)
    has_exports = matrix.sum(axis=1) > 0
    has_exporters = matrix.sum(axis=0) > 0
    matrix = matrix[has_exports][:, has_exporters]
    fitness = np.ones(matrix.shape[0])
    complexity = np.ones(matrix.shape[1])
    for _ in range(iterations):
        new_fitness = matrix @ complexity
        new_complexity = 1.0 / (matrix.T @ (1.0 / np.maximum(fitness, 1e-300)))
        fitness = new_fitness / new_fitness.mean()
        complexity = new_complexity / new_complexity.mean()
    full_fitness = np.full(exports_competitively.shape[0], np.nan)
    full_complexity = np.full(exports_competitively.shape[1], np.nan)
    full_fitness[has_exports] = fitness
    full_complexity[has_exporters] = complexity
    return full_fitness, full_complexity


def _log(values: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(values, LOG_FLOOR))


class FitnessComplexityFeatures:
    """Country fitness, product complexity, their gap, and the country's fitness growth over three years."""

    feature_names = ["country_log_fitness", "product_log_complexity", "complexity_minus_fitness", "fitness_growth_three_years"]

    def compute(self, candidates: CandidatePairs, origin_view: RcaPanelView) -> np.ndarray:
        origin_year = candidates.origin_year
        fitness, complexity = fitness_and_complexity(origin_view.exports_competitively(origin_year))
        earlier_year = max(origin_year - TREND_YEARS, origin_view.first_year)
        earlier_fitness, _ = fitness_and_complexity(origin_view.exports_competitively(earlier_year))
        country_fitness = _log(fitness)[candidates.country_indices]
        product_complexity = _log(complexity)[candidates.product_indices]
        return np.column_stack([
            country_fitness,
            product_complexity,
            product_complexity - country_fitness,
            country_fitness - _log(earlier_fitness)[candidates.country_indices],
        ])
