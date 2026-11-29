"""Walk-forward (rolling-origin) evaluation.

Every decision year t:
  1. forecasts made `horizon_years` ago mature: their outcomes are revealed and scored,
  2. the model may learn from every outcome that became known in year t (unless "frozen"),
  3. the model forecasts `horizon_years` ahead using only data up to year t.

Information rule: at decision year t the model only ever sees panel data up to year t and
labels whose label year is at most t.

`first_learning_decision_year` lets the test period run with the validated model for every policy:
learning starts in that year and first catches up on every outcome revealed since the first decision year.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from Lib.candidates import build_candidates, reveal_labels
from Lib.rca_panel import COMPETITIVE_EXPORT_RCA_THRESHOLD, RcaPanel
from Lib.shared_types import CandidatePairs, ExportRecommender, ForecastRecord, LabeledCandidates, UpdatePolicy


def run_walk_forward(
    model: ExportRecommender,
    panel: RcaPanel,
    first_label_year: int,
    last_label_year: int,
    horizon_years: int,
    update_policy: UpdatePolicy,
    minimum_export_value_usd: float,
    persistence_years: int = 1,
    first_learning_decision_year: Optional[int] = None,
    success_threshold: float = COMPETITIVE_EXPORT_RCA_THRESHOLD,
) -> list[ForecastRecord]:
    """Forecast every label year in [first_label_year, last_label_year], learning as outcomes arrive.

    The model must already be trained on everything known at the first decision year
    (first_label_year - horizon_years). Memory-based models always use the newest visible data;
    the update policy only changes models with trained parameters.
    """
    if last_label_year > panel.last_year:
        raise ValueError(f"The panel ends in {panel.last_year}; cannot evaluate label year {last_label_year}.")

    first_decision_year = first_label_year - horizon_years
    first_learning_decision_year = max(first_learning_decision_year or first_decision_year + 1, first_decision_year + 1)
    last_learned_label_year = first_decision_year  # the trained model already knows outcomes up to here
    pending_forecasts_by_label_year: dict[int, tuple[CandidatePairs, np.ndarray]] = {}
    forecast_records: list[ForecastRecord] = []

    for decision_year in range(first_decision_year, last_label_year + 1):
        visible_panel = panel.up_to(decision_year)

        # 1. Score the forecasts that mature this year
        if decision_year in pending_forecasts_by_label_year:
            candidates, predicted_scores = pending_forecasts_by_label_year.pop(decision_year)
            revealed_labels = reveal_labels(
                candidates, visible_panel, decision_year, minimum_export_value_usd, persistence_years, success_threshold
            )
            forecast_records.append(ForecastRecord(decision_year, candidates, predicted_scores, revealed_labels))

        # 2. Learn from every outcome that became known since the last update (one update per label year)
        if update_policy != "frozen" and decision_year >= first_learning_decision_year:
            for matured_label_year in range(last_learned_label_year + 1, decision_year + 1):
                matured_origin_year = matured_label_year - horizon_years
                matured_candidates = build_candidates(visible_panel.up_to(matured_origin_year), matured_origin_year)
                matured_labels = reveal_labels(
                    matured_candidates, visible_panel, matured_label_year, minimum_export_value_usd, persistence_years,
                    success_threshold,
                )
                model.update(
                    LabeledCandidates(matured_candidates, matured_label_year, matured_labels), visible_panel, update_policy
                )
            last_learned_label_year = decision_year

        # 3. Forecast from today's information only
        target_label_year = decision_year + horizon_years
        if target_label_year <= last_label_year:
            candidates = build_candidates(visible_panel, decision_year)
            predicted_scores = model.score(candidates, visible_panel)
            pending_forecasts_by_label_year[target_label_year] = (candidates, predicted_scores)

    return forecast_records
