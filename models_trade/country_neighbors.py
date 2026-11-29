"""User-based collaborative filtering: what do countries with similar export baskets export?

Corresponds to the "structural peers" idea in the diversification literature and to
user-based similarity recommenders in the course book (ch. 4).
"""
from __future__ import annotations

import numpy as np

from Lib.rca_panel import RcaPanelView
from Lib.shared_types import CandidatePairs, StatelessRecommender


class CountryNeighbors(StatelessRecommender):
    """Score = similarity-weighted share of the k most similar countries that export the product.

    Country similarity is the cosine similarity of their binary export baskets (RCA >= 1).
    """

    def __init__(self, neighbor_count: int = 10) -> None:
        self.neighbor_count = neighbor_count
        self.name = f"country_neighbors_k{neighbor_count}"

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        export_matrix = panel_view.exports_competitively(candidates.origin_year).astype(np.float64)

        # Cosine similarity between all countries' export baskets
        basket_norms = np.linalg.norm(export_matrix, axis=1)
        norm_products = np.outer(basket_norms, basket_norms)
        country_similarity = np.divide(
            export_matrix @ export_matrix.T,
            norm_products,
            out=np.zeros((len(export_matrix), len(export_matrix))),
            where=norm_products > 0,
        )
        np.fill_diagonal(country_similarity, -1.0)  # a country is never its own neighbor

        # Indices and weights of each country's k nearest neighbors
        neighbor_count = min(self.neighbor_count, len(export_matrix) - 1)
        neighbor_indices = np.argpartition(-country_similarity, neighbor_count - 1, axis=1)[:, :neighbor_count]
        neighbor_weights = np.clip(np.take_along_axis(country_similarity, neighbor_indices, axis=1), 0.0, None)

        # Weighted share of neighbors exporting each product: countries x products
        weighted_neighbor_exports = np.einsum("ck,ckp->cp", neighbor_weights, export_matrix[neighbor_indices])
        weight_totals = neighbor_weights.sum(axis=1, keepdims=True)
        neighbor_share = np.divide(
            weighted_neighbor_exports,
            weight_totals,
            out=np.zeros_like(weighted_neighbor_exports),
            where=weight_totals > 0,
        )
        return neighbor_share[candidates.country_indices, candidates.product_indices]
