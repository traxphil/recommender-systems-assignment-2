"""Section 2: the gravity model of trade as a recommender signal ("missing trade").

1. Every forecast year, a PPML gravity regression (Santos Silva & Tenreyro 2006) on overall bilateral trade
   (solved exactly by alternating between the fixed effects and the coefficients, fit_ppml_with_fixed_effects):
       trade_ij = exp(exporter_i + importer_j + beta . x_ij),
   with exporter and importer fixed effects (Anderson & van Wincoop 2003) and pair variables x_ij from CEPII and
   the sanctions data: distance, shared border, common language, colonial tie, trade agreement, both in the WTO,
   any sanction and import restrictions between the two (either direction). Only that year's data are used.
2. For one product, the pair term exp(beta . x_ij) is combined with how much each exporter sells and each importer
   buys of *that* product, so that the expected flows add up to the actual totals (the PPML property; solved by
   iterative proportional fitting). The result is the flow the gravity model expects between the two countries.
3. Features: the expected flow (relative to the link floor), the gap between expected and actual flow (a pair that
   "should" trade but does not is the classic candidate), and how much more the two countries trade overall than
   gravity predicts (an unusually close relationship).
"""
from __future__ import annotations

import numpy as np

from Lib.external_data import ExternalSignals
from Lib.rca_panel import RcaPanelView
from Lib.shared_types import CandidatePairs, StatelessRecommender

GRAVITY_PAIR_SIGNALS = ("log_distance", "contiguous", "common_language", "colonial_tie", "trade_agreement", "both_wto")
SYMMETRIC_SANCTION_SIGNALS = ("sanction_active", "import_restriction")
PROPORTIONAL_FITTING_ROUNDS = 200


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=np.float64), where=denominator > 0)


class GravityModel:
    """Yearly PPML fits on overall trade, cached by year and shared by every product (and every model copy)."""

    def __init__(self, signals: ExternalSignals) -> None:
        self.signals = signals
        self._fits_by_year: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # year -> (pair term, fitted overall trade)
        self.coefficients_by_year: dict[int, dict[str, float]] = {}

    def __deepcopy__(self, memo: dict) -> "GravityModel":
        return self

    def _pair_variables(self, year: int) -> tuple[np.ndarray, list[str]]:
        """[countries, countries, variables]; missing values replaced by the variable's mean (indicators: 0)."""
        view = self.signals.up_to(year)
        layers, names = [], []
        for name in GRAVITY_PAIR_SIGNALS:
            if view.has(name):
                layers.append(view.pair(name, year).astype(np.float64))
                names.append(name)
        for name in SYMMETRIC_SANCTION_SIGNALS:
            if view.has(name):
                values = view.pair(name, year).astype(np.float64)
                layers.append(np.fmax(values, values.T))
                names.append(f"{name}_either_way")
        if not layers:
            return np.zeros((len(self.signals.country_codes),) * 2 + (0,)), names
        variables = np.stack(layers, axis=-1)
        for position, name in enumerate(names):
            layer = variables[..., position]
            fill_value = np.nanmean(layer) if name == "log_distance" else 0.0
            layer[np.isnan(layer)] = 0.0 if np.isnan(fill_value) else fill_value
        return variables, names

    def fit_year(self, year: int, overall_trade: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(pair term exp(beta . x_ij) with zero diagonal, fitted overall trade) for one year."""
        if year in self._fits_by_year:
            return self._fits_by_year[year]
        variables, names = self._pair_variables(year)
        coefficients, fitted = fit_ppml_with_fixed_effects(overall_trade.astype(np.float64), variables)
        pair_term = np.exp(np.clip(variables @ coefficients, -50, 50)) if names else np.ones(overall_trade.shape)
        np.fill_diagonal(pair_term, 0.0)
        self._fits_by_year[year] = (pair_term, fitted)
        self.coefficients_by_year[year] = dict(zip(names, coefficients.tolist()))
        return pair_term, fitted


def fit_ppml_with_fixed_effects(
    trade: np.ndarray, variables: np.ndarray, outer_rounds: int = 60, tolerance: float = 1e-7
) -> tuple[np.ndarray, np.ndarray]:
    """PPML gravity: trade_ij ~ Poisson(exporter_i x importer_j x exp(beta . x_ij)), i != j. Returns (beta, fitted).

    Block-coordinate ascent on the (concave) Poisson log-likelihood: for a given beta, the exporter and importer
    effects have a closed form (the fitted flows must reproduce every exporter's and importer's total: iterative
    proportional fitting); for given effects, beta takes a Newton step with step halving. Each block can only raise
    the likelihood, so it converges to the PPML estimate without building thousands of dummy columns.
    """
    off_diagonal = ~np.eye(trade.shape[0], dtype=bool)
    scale = max(trade[off_diagonal].mean(), 1.0)
    flows = np.where(off_diagonal, trade, 0.0) / scale
    exporter_totals, importer_totals = flows.sum(axis=1), flows.sum(axis=0)
    variable_count = variables.shape[-1]
    coefficients = np.zeros(variable_count)

    def fixed_effects(pair_term: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        exporter_effect = (exporter_totals > 0).astype(np.float64)
        importer_effect = (importer_totals > 0).astype(np.float64)
        for _ in range(PROPORTIONAL_FITTING_ROUNDS):
            exporter_effect = _safe_divide(exporter_totals, pair_term @ importer_effect)
            importer_effect = _safe_divide(importer_totals, pair_term.T @ exporter_effect)
        return exporter_effect, importer_effect

    def pair_term_for(beta: np.ndarray) -> np.ndarray:
        term = np.exp(np.clip(variables @ beta, -50, 50)) if variable_count else np.ones(flows.shape)
        return np.where(off_diagonal, term, 0.0)

    pair_term = pair_term_for(coefficients)
    exporter_effect, importer_effect = fixed_effects(pair_term)
    for _ in range(outer_rounds if variable_count else 0):
        effects = exporter_effect[:, None] * importer_effect[None, :]
        fitted = effects * pair_term

        def objective(beta: np.ndarray) -> float:  # log-likelihood in beta for fixed effects (up to constants)
            return float((flows * (variables @ beta)).sum() - (effects * pair_term_for(beta)).sum())

        residual = (flows - fitted)[off_diagonal]
        pair_variables = variables[off_diagonal]
        gradient = pair_variables.T @ residual
        hessian = (pair_variables * fitted[off_diagonal][:, None]).T @ pair_variables
        hessian += 1e-9 * np.eye(variable_count) + 1e-6 * np.diag(np.diag(hessian))
        step = np.linalg.solve(hessian, gradient)
        current = objective(coefficients)
        for _ in range(20):  # step halving: the likelihood must not fall
            if objective(coefficients + step) >= current - 1e-12:
                break
            step = step / 2
        coefficients = coefficients + step
        pair_term = pair_term_for(coefficients)
        exporter_effect, importer_effect = fixed_effects(pair_term)
        if np.max(np.abs(step)) < tolerance:
            break
    fitted = exporter_effect[:, None] * importer_effect[None, :] * pair_term * scale
    return coefficients, fitted


def expected_product_flows(pair_term: np.ndarray, product_flows: np.ndarray) -> np.ndarray:
    """Flows a gravity model expects for one product: exporter x importer x pair term, matching the actual totals."""
    exporter_totals, importer_totals = product_flows.sum(axis=1), product_flows.sum(axis=0)
    exporter_factor = (exporter_totals > 0).astype(np.float64)
    importer_factor = (importer_totals > 0).astype(np.float64)
    for _ in range(PROPORTIONAL_FITTING_ROUNDS):
        exporter_factor = _safe_divide(exporter_totals, pair_term @ importer_factor)
        importer_factor = _safe_divide(importer_totals, pair_term.T @ exporter_factor)
    return exporter_factor[:, None] * pair_term * importer_factor[None, :]


class GravityExpectedFlow:
    """Feature component: expected flow, expected-minus-actual gap, and overall trade beyond gravity."""

    feature_names = ["gravity_expected_strength", "gravity_gap", "overall_trade_beyond_gravity"]
    monotone_directions = {"gravity_expected_strength": 1}  # a larger expected flow can only make the link more likely

    def __init__(self, gravity_model: GravityModel) -> None:
        self.gravity_model = gravity_model

    def compute(self, candidates: CandidatePairs, origin_view: RcaPanelView) -> np.ndarray:
        origin_year = candidates.origin_year
        overall_trade = origin_view.partner_export_values(origin_year)
        pair_term, fitted_overall = self.gravity_model.fit_year(origin_year, overall_trade)
        product_flows = origin_view.export_values(origin_year)
        expected = expected_product_flows(pair_term, product_flows)
        pairs = (candidates.country_indices, candidates.product_indices)
        link_threshold = origin_view.link_threshold(origin_year)[pairs] if origin_view.panel.link_floor_usd else np.full(len(candidates), 1e6)
        expected_strength = np.log1p(expected[pairs] / link_threshold)
        actual_strength = np.log1p(product_flows[pairs] / link_threshold)
        beyond_gravity = np.log((overall_trade[pairs] + 1e6) / (fitted_overall[pairs] + 1e6))
        return np.column_stack([expected_strength, expected_strength - actual_strength, beyond_gravity])


class GravityExpectedFlowSignal(StatelessRecommender):
    """Single signal for the comparison table: rank candidates by the flow the gravity model expects."""

    name = "gravity_expected_flow"

    def __init__(self, gravity_model: GravityModel) -> None:
        self.component = GravityExpectedFlow(gravity_model)

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        return self.component.compute(candidates, panel_view.up_to(candidates.origin_year))[:, 0]
