"""Section 2 features built from trade data only: network link prediction, market structure and product context.

LinkPredictionHeuristics   classic link-prediction scores (Liben-Nowell & Kleinberg 2007) on two networks:
                           the overall trade network (all products) and this product's exporter -> importer network
SupplierConcentration      how dependent the importer is on few suppliers, and the exporter's weight and momentum
                           in the product's world market (capacity expansion: e.g. US LNG after 2016)
ProductContextFeatures     size, growth and density of the product's whole network, so that one model can be
                           trained across many products (models_trade/pooled_link_trees.py)

All of them read the panel up to the forecast (origin) year only.
"""
from __future__ import annotations

import numpy as np

from Lib.rca_panel import RcaPanelView
from Lib.shared_types import CandidatePairs
from models_trade.history_features import TREND_YEARS, log_millions

OVERALL_TRADE_LINK_FLOOR_USD = 10e6  # two countries count as trade partners from $10m of trade (all products, either way)


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=np.float64), where=denominator > 0)


class LinkPredictionHeuristics:
    """Common neighbours, Adamic-Adar and resource allocation, on the overall and the product network.

    common_trade_partners      countries that trade with both the exporter and the importer (all products)
    adamic_adar_trade_partners the same, with partners that trade with everyone counting less (1 / log degree)
    product_resource_allocation paths exporter -> importer k <- exporter m -> importer: the exporter already sells to
                               customers of exporters that sell to this importer; each step is divided by how many
                               links the intermediate country has (resource allocation, Zhou et al. 2009)
    """

    feature_names = ["common_trade_partners", "adamic_adar_trade_partners", "product_resource_allocation"]

    def compute(self, candidates: CandidatePairs, origin_view: RcaPanelView) -> np.ndarray:
        origin_year = candidates.origin_year
        pairs = (candidates.country_indices, candidates.product_indices)

        overall_trade = origin_view.partner_export_values(origin_year)
        partners = ((overall_trade + overall_trade.T) >= OVERALL_TRADE_LINK_FLOOR_USD).astype(np.float64)
        np.fill_diagonal(partners, 0.0)
        partner_counts = partners.sum(axis=1)
        common_partners = partners @ partners
        adamic_adar_weights = _safe_divide(np.ones_like(partner_counts), np.log(np.maximum(partner_counts, 1.0)))
        adamic_adar = (partners * adamic_adar_weights[None, :]) @ partners

        product_links = origin_view.exports_competitively(origin_year).astype(np.float64)  # exporter x importer
        importer_degree, exporter_degree = product_links.sum(axis=0), product_links.sum(axis=1)
        exporter_similarity = (product_links * _safe_divide(np.ones_like(importer_degree), importer_degree)[None, :]) @ product_links.T
        resource_allocation = (exporter_similarity * _safe_divide(np.ones_like(exporter_degree), exporter_degree)[None, :]) @ product_links

        return np.column_stack([
            np.log1p(common_partners[pairs]),
            adamic_adar[pairs],
            resource_allocation[pairs],
        ])


class SupplierConcentration:
    """Importer dependence on few suppliers; exporter's world market share and its change over three years."""

    feature_names = [
        "importer_supplier_concentration",
        "importer_top_supplier_share",
        "exporter_world_share",
        "exporter_world_share_change_three_years",
    ]

    def compute(self, candidates: CandidatePairs, origin_view: RcaPanelView) -> np.ndarray:
        origin_year = candidates.origin_year
        earlier_year = max(origin_year - TREND_YEARS, origin_view.first_year)
        flows_now = origin_view.export_values(origin_year)
        flows_before = origin_view.export_values(earlier_year)

        importer_totals = flows_now.sum(axis=0)
        supplier_shares = _safe_divide(flows_now, importer_totals[None, :])  # share of each supplier in each importer
        concentration = (supplier_shares ** 2).sum(axis=0)  # Herfindahl index; 0 when the importer buys nothing
        top_supplier_share = supplier_shares.max(axis=0)

        world_now, world_before = flows_now.sum(), flows_before.sum()
        exporter_share_now = flows_now.sum(axis=1) / world_now if world_now > 0 else np.zeros(flows_now.shape[0])
        exporter_share_before = flows_before.sum(axis=1) / world_before if world_before > 0 else np.zeros(flows_now.shape[0])

        exporters, importers = candidates.country_indices, candidates.product_indices
        return np.column_stack([
            concentration[importers],
            top_supplier_share[importers],
            exporter_share_now[exporters],
            (exporter_share_now - exporter_share_before)[exporters],
        ])


class ProductContextFeatures:
    """The product's whole network at the forecast year (the same value for every candidate of that product)."""

    feature_names = ["product_log_world_trade", "product_world_trade_growth_three_years", "product_log_link_count",
                     "product_log_link_floor", "product_link_share"]

    def compute(self, candidates: CandidatePairs, origin_view: RcaPanelView) -> np.ndarray:
        origin_year = candidates.origin_year
        earlier_year = max(origin_year - TREND_YEARS, origin_view.first_year)
        world_now = log_millions(np.array([origin_view.export_values(origin_year).sum()]))[0]
        world_before = log_millions(np.array([origin_view.export_values(earlier_year).sum()]))[0]
        link_count = np.log1p(origin_view.exports_competitively(origin_year).sum())
        link_floor = origin_view.panel.link_floor_usd or 1e6
        values = [world_now, world_now - world_before, link_count, np.log10(link_floor), origin_view.panel.link_share or 0.0]
        return np.tile(np.asarray(values, dtype=np.float64), (len(candidates), 1))
