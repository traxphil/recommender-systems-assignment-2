"""Item-based collaborative filtering: the "product space" density of Hidalgo et al. (2007).

A country is likely to start exporting products that are similar to the ones it already exports
competitively. Two products are similar when the same countries tend to export both.

Source: Hidalgo, Klinger, Barabasi, Hausmann (2007), "The Product Space Conditions the Development
of Nations", Science 317. Cosine and Jaccard are the alternative similarities from the course book (ch. 4).
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from Lib.rca_panel import RcaPanelView
from Lib.shared_types import CandidatePairs, StatelessRecommender

ProductSimilarity = Literal["proximity", "cosine", "jaccard"]


def product_similarity_matrix(exports_competitively: np.ndarray, similarity: ProductSimilarity) -> np.ndarray:
    """Products x products similarity computed from the countries x products export matrix.

    proximity (Hidalgo 2007): phi_pq = min(P(exports p | exports q), P(exports q | exports p))
                                     = both / max(ubiquity_p, ubiquity_q)
    cosine                  : both / sqrt(ubiquity_p * ubiquity_q)
    jaccard                 : both / (ubiquity_p + ubiquity_q - both)
    """
    export_matrix = exports_competitively.astype(np.float64)
    countries_exporting_both = export_matrix.T @ export_matrix
    ubiquity = np.diag(countries_exporting_both).copy()  # number of countries exporting each product

    if similarity == "proximity":
        denominator = np.maximum.outer(ubiquity, ubiquity)
    elif similarity == "cosine":
        denominator = np.sqrt(np.outer(ubiquity, ubiquity))
    elif similarity == "jaccard":
        denominator = ubiquity[:, None] + ubiquity[None, :] - countries_exporting_both
    else:
        raise ValueError(f"Unknown similarity '{similarity}'.")

    similarity_matrix = np.divide(
        countries_exporting_both,
        denominator,
        out=np.zeros_like(countries_exporting_both),
        where=denominator > 0,
    )
    np.fill_diagonal(similarity_matrix, 0.0)
    return similarity_matrix


class ProductSpaceDensity(StatelessRecommender):
    """Score = similarity-weighted share of related products the country already exports.

    density_cp = sum_q phi_pq * M_cq / sum_q phi_pq   (M_cq = 1 if the country exports q competitively)
    """

    def __init__(self, similarity: ProductSimilarity = "proximity") -> None:
        self.similarity = similarity
        self.name = f"density_{similarity}"

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        exports_competitively = panel_view.exports_competitively(candidates.origin_year)
        similarity_matrix = product_similarity_matrix(exports_competitively, self.similarity)

        related_exports = exports_competitively.astype(np.float64) @ similarity_matrix  # countries x products
        total_similarity = similarity_matrix.sum(axis=0)
        density = np.divide(
            related_exports,
            total_similarity,
            out=np.zeros_like(related_exports),
            where=total_similarity > 0,
        )
        return density[candidates.country_indices, candidates.product_indices]
