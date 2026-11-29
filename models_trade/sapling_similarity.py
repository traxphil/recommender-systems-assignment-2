"""Sapling Similarity collaborative filtering (Albora, Rossi Mori & Zaccaria 2023).

Classic similarities (co-occurrence, cosine, Jaccard, the product-space proximity) can only say "similar" or "not
similar". Sapling Similarity asks how much knowing that a country exports product q reduces the uncertainty about
whether it exports product p, like the first split of a decision tree (a "sapling"): the relative reduction of the
Gini impurity. It is negative when exporting q makes p *less* likely than average, so unrelated products can push a
score down instead of just being ignored.

Source: Albora, Rossi Mori, Zaccaria (2023), "Sapling Similarity: a performing and interpretable memory-based tool
for recommendation", Knowledge-Based Systems 275 (arXiv:2210.07039), Eqs. 7-8 (similarity) and 10-12 (SSCF).
On the country x product export matrix, the hybrid with item weight gamma = 0.7 was the best of the similarity-based
recommenders and ahead of NMF and LightGCN (their Table 2), so that value is used here without tuning.
"""
from __future__ import annotations

import numpy as np

from Lib.rca_panel import RcaPanelView
from Lib.shared_types import CandidatePairs, StatelessRecommender

PAPER_ITEM_WEIGHT = 0.7  # gamma of SSCF on the country-export data in Albora et al. (2023)


def sapling_similarity_matrix(binary_matrix: np.ndarray) -> np.ndarray:
    """Columns x columns Sapling Similarity of a users x items 0/1 matrix (diagonal set to 0).

    For items a, b with co-occurrence c = (number of users with both), degrees k_a, k_b and N users:
        f_ab = [c (1 - c / k_b) + (k_a - c) (1 - (k_a - c) / (N - k_b))] / [k_a (1 - k_a / N)]
        B_ab = 1 - f_ab     if c N >= k_a k_b   (more co-occurrence than chance)
        B_ab = -(1 - f_ab)  otherwise
    f is the Gini impurity of "has item a" after splitting the users on "has item b", relative to before.
    Items that every user or no user has carry no information: their rows and columns are 0.
    """
    matrix = binary_matrix.astype(np.float64)
    user_count = matrix.shape[0]
    co_occurrence = matrix.T @ matrix
    degrees = np.diag(co_occurrence).copy()
    degree_a = degrees[:, None]
    degree_b = degrees[None, :]
    is_informative = (degrees > 0) & (degrees < user_count)
    valid = is_informative[:, None] & is_informative[None, :]

    with np.errstate(divide="ignore", invalid="ignore"):
        impurity_after = (
            co_occurrence * (1.0 - co_occurrence / degree_b)
            + (degree_a - co_occurrence) * (1.0 - (degree_a - co_occurrence) / (user_count - degree_b))
        )
        impurity_before = degree_a * (1.0 - degree_a / user_count)
        reduction = 1.0 - impurity_after / impurity_before
    reduction = np.where(valid, np.nan_to_num(reduction, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    is_positive = co_occurrence * user_count >= degree_a * degree_b
    similarity = np.where(is_positive, reduction, -reduction)
    np.fill_diagonal(similarity, 0.0)
    return similarity


class SaplingCollaborativeFiltering(StatelessRecommender):
    """Hybrid of item-based and user-based CF with Sapling Similarity weights (SSCF).

    item-based : score_cp = sum_q B_pq M_cq / sum_q |B_pq|      (products related to what the country exports)
    user-based : score_cp = sum_d B_cd M_dp / sum_d |B_cd|      (what countries with similar baskets export)
    SSCF       = (1 - gamma) x user-based + gamma x item-based
    M = exports competitively (RCA >= 1) in the origin year.
    """

    name = "sapling_similarity"

    def __init__(self, item_weight: float = PAPER_ITEM_WEIGHT) -> None:
        self.item_weight = item_weight

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        return self.score_matrix(panel_view, candidates.origin_year)[candidates.country_indices, candidates.product_indices]

    def score_matrix(self, panel_view: RcaPanelView, year: int) -> np.ndarray:
        exports_competitively = panel_view.exports_competitively(year).astype(np.float64)
        product_similarity = sapling_similarity_matrix(exports_competitively)
        country_similarity = sapling_similarity_matrix(exports_competitively.T)
        item_based = _weighted_average(exports_competitively @ product_similarity, np.abs(product_similarity).sum(axis=0)[None, :])
        user_based = _weighted_average(country_similarity @ exports_competitively, np.abs(country_similarity).sum(axis=1)[:, None])
        return (1.0 - self.item_weight) * user_based + self.item_weight * item_based


def _weighted_average(weighted_sum: np.ndarray, total_weight: np.ndarray) -> np.ndarray:
    total_weight = np.broadcast_to(total_weight, weighted_sum.shape)
    return np.divide(weighted_sum, total_weight, out=np.zeros_like(weighted_sum), where=total_weight > 0)
