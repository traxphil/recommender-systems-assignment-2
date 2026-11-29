"""Memory-based models that use the trade network between countries.

Task 1 (which product does a country start exporting?):
    TradePartnerNeighbors  - what do the country's main trading partners export?   (socially-aware CF, book ch. 6.4)
    GeographicNeighbors    - what do countries across its land borders export?     (Bahar, Hausmann & Hidalgo 2014)
    CustomerDemandPull     - how much do the country's export destinations import the product?
Task 3 (which exporter starts selling to which importer?):
    ExistingTradeRelationship - how much do the two countries already trade overall?

All of them use only the panel data of the origin year (through the look-ahead-guarded view).
"""
from __future__ import annotations

import numpy as np

from Lib.rca_panel import RcaPanelView
from Lib.shared_types import CandidatePairs, StatelessRecommender


def row_normalized(weights: np.ndarray) -> np.ndarray:
    """Divide every row by its sum (rows that sum to zero stay zero)."""
    row_sums = weights.sum(axis=1, keepdims=True)
    return np.divide(weights, row_sums, out=np.zeros_like(weights), where=row_sums > 0)


class TradePartnerNeighbors(StatelessRecommender):
    """Score = trade-weighted share of the country's partners that export the product competitively.

    Partner weight = total trade in both directions with that partner / the country's total trade.
    """

    name = "trade_partner_neighbors"

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        partner_exports = panel_view.partner_export_values(candidates.origin_year)
        total_trade_between_countries = partner_exports + partner_exports.T
        np.fill_diagonal(total_trade_between_countries, 0.0)
        partner_weights = row_normalized(total_trade_between_countries)

        exports_competitively = panel_view.exports_competitively(candidates.origin_year).astype(np.float64)
        partner_share = partner_weights @ exports_competitively
        return partner_share[candidates.country_indices, candidates.product_indices]


class GeographicNeighbors(StatelessRecommender):
    """Score = share of the country's land neighbours that export the product competitively (0 for islands)."""

    name = "geographic_neighbors"

    def __init__(self, land_borders: np.ndarray) -> None:
        """`land_borders`: boolean countries x countries matrix aligned with the panel's country order."""
        self.neighbor_weights = row_normalized(land_borders.astype(np.float64))

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        exports_competitively = panel_view.exports_competitively(candidates.origin_year).astype(np.float64)
        neighbor_share = self.neighbor_weights @ exports_competitively
        return neighbor_share[candidates.country_indices, candidates.product_indices]


class CustomerDemandPull(StatelessRecommender):
    """Score = export-weighted import intensity of the product among the country's customers.

    customer weight   = share of the country's exports that go to that customer
    import intensity  = the customer's "import RCA" for the product:
                        (customer imports of p / customer total imports) / (world imports of p / world imports)
    Returned as log(1 + score), since a few large importers would otherwise dominate.
    """

    name = "customer_demand_pull"

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        origin_year = candidates.origin_year
        export_shares_by_customer = row_normalized(panel_view.partner_export_values(origin_year).copy())
        np.fill_diagonal(export_shares_by_customer, 0.0)

        imports = panel_view.import_values(origin_year)
        customer_import_totals = imports.sum(axis=1, keepdims=True)
        world_product_imports = imports.sum(axis=0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            import_intensity = (imports / customer_import_totals) / (world_product_imports / imports.sum())
        import_intensity = np.nan_to_num(import_intensity, nan=0.0, posinf=0.0, neginf=0.0)

        demand_pull = export_shares_by_customer @ import_intensity
        return np.log1p(demand_pull[candidates.country_indices, candidates.product_indices])


class ExistingTradeRelationship(StatelessRecommender):
    """Task 3: score = log(1 + total trade between exporter and importer across all products)."""

    name = "existing_trade_relationship"

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        partner_exports = panel_view.partner_export_values(candidates.origin_year)
        total_trade_between_countries = partner_exports + partner_exports.T
        return np.log1p(total_trade_between_countries[candidates.country_indices, candidates.product_indices])
