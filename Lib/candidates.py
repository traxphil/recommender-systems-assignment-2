"""Which pairs are candidates at an origin year, and which of them "appear" later.

Definitions (also the slide that explains the task):
    candidate at origin year t : RCA < 0.5 in each of the years t-2, t-1 and t (clearly not exported yet)
    positive at label year L   : RCA >= 1 in each of the last `persistence_years` years up to L
                                 and an export value above a floor in L (a lasting new export, not a one-off)

With horizon 3 and persistence 2, a positive means: competitive in both t+2 and t+3.
Task 3 uses the same rules on link strength (flow / floor) instead of RCA.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from Lib.rca_panel import COMPETITIVE_EXPORT_RCA_THRESHOLD, RcaPanel, RcaPanelView
from Lib.shared_types import CandidatePairs, LabeledCandidates

ABSENCE_RCA_THRESHOLD = 0.5
ABSENCE_LOOKBACK_YEARS = 3


def earliest_origin_year(panel_first_year: int) -> int:
    """First origin year with a full absence window behind it."""
    return panel_first_year + ABSENCE_LOOKBACK_YEARS - 1


def build_candidates(panel_view: RcaPanelView, origin_year: int) -> CandidatePairs:
    """All allowed pairs with RCA below the absence threshold in every year of the lookback window."""
    if origin_year < earliest_origin_year(panel_view.first_year):
        raise ValueError(f"Origin year {origin_year} has fewer than {ABSENCE_LOOKBACK_YEARS} years of history.")
    rca_in_window = panel_view.rca_window(origin_year - ABSENCE_LOOKBACK_YEARS + 1, origin_year)
    is_clearly_absent = (rca_in_window < ABSENCE_RCA_THRESHOLD).all(axis=0)
    if panel_view.allowed_pairs is not None:
        is_clearly_absent &= panel_view.allowed_pairs
    row_indices, column_indices = np.nonzero(is_clearly_absent)
    return CandidatePairs(origin_year, row_indices, column_indices)


def reveal_labels(
    candidates: CandidatePairs,
    panel_view: RcaPanelView,
    label_year: int,
    minimum_export_value_usd: float,
    persistence_years: int = 1,
    success_threshold: float = COMPETITIVE_EXPORT_RCA_THRESHOLD,
) -> np.ndarray:
    """True where RCA >= `success_threshold` in every one of the last `persistence_years` years up to the label year."""
    pair_positions = (candidates.country_indices, candidates.product_indices)
    is_positive = panel_view.export_values(label_year)[pair_positions] >= minimum_export_value_usd
    for year in range(label_year - persistence_years + 1, label_year + 1):
        is_positive &= panel_view.rca(year)[pair_positions] >= success_threshold
    return is_positive


def build_labeled_sets(
    panel: RcaPanel,
    label_years: Iterable[int],
    horizon_years: int,
    minimum_export_value_usd: float,
    persistence_years: int = 1,
    success_threshold: float = COMPETITIVE_EXPORT_RCA_THRESHOLD,
) -> list[LabeledCandidates]:
    """One LabeledCandidates per label year, with candidates taken at label_year - horizon_years."""
    if persistence_years > horizon_years:
        raise ValueError("The persistence window cannot start before the origin year.")
    labeled_sets = []
    for label_year in label_years:
        origin_year = label_year - horizon_years
        view_until_label_year = panel.up_to(label_year)
        candidates = build_candidates(view_until_label_year.up_to(origin_year), origin_year)
        labels = reveal_labels(
            candidates, view_until_label_year, label_year, minimum_export_value_usd, persistence_years, success_threshold
        )
        labeled_sets.append(LabeledCandidates(candidates, label_year, labels))
    return labeled_sets


def describe_labeled_sets(labeled_sets: Sequence[LabeledCandidates], split_name: str) -> pd.DataFrame:
    """Candidate and positive counts per label year, for the data section of the presentation."""
    return pd.DataFrame(
        {
            "split": split_name,
            "origin_year": [labeled_set.origin_year for labeled_set in labeled_sets],
            "label_year": [labeled_set.label_year for labeled_set in labeled_sets],
            "candidates": [len(labeled_set.labels) for labeled_set in labeled_sets],
            "positives": [int(labeled_set.labels.sum()) for labeled_set in labeled_sets],
            "positive_rate": [float(labeled_set.labels.mean()) for labeled_set in labeled_sets],
        }
    )
