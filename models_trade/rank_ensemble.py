"""Rank-averaging ensemble: a weighted average of the members' percentile ranks.

Members are trained separately. Their scores live on different scales (logits, probabilities, dot
products), so each member's scores are turned into percentile ranks within the candidate set first.
The weights are chosen by a grid search on the validation years and then frozen; in the walk-forward,
every member keeps learning according to the update policy.

Agreement (Section 2): with agreement_weight a > 0 the score is (1 - a) x weighted mean rank + a x lowest member
rank, so a candidate only scores high when every member ranks it high. Disagreement between members is a sign of
uncertainty, and this turns it into fewer, safer predictions.
"""
from __future__ import annotations

from itertools import combinations
from typing import Sequence

import numpy as np
import pandas as pd
from Lib.calibration import percentile_ranks
from Lib.evaluation import average_precision, summarize_ranking_metrics
from Lib.rca_panel import RcaPanelView
from Lib.shared_types import CandidatePairs, ExportRecommender, LabeledCandidates, UpdatePolicy


def weight_grid(member_count: int, steps: int) -> list[tuple[int, ...]]:
    """Every way to split `steps` equal parts among the members (stars and bars)."""
    grid = []
    for bar_positions in combinations(range(steps + member_count - 1), member_count - 1):
        boundaries = (-1,) + bar_positions + (steps + member_count - 1,)
        grid.append(tuple(boundaries[position + 1] - boundaries[position] - 1 for position in range(member_count)))
    return grid


def selection_metric_value(labels: np.ndarray, scores: np.ndarray, row_indices: np.ndarray, metric: str, top_k: int) -> float:
    """The selection metric of one validation year; the two average precisions are computed without a Python loop over
    rows (thousands of weight combinations are scored), with exactly the definition of Lib.evaluation."""
    labels = np.asarray(labels, dtype=bool)
    if metric == "global_average_precision":
        return average_precision(labels, scores)
    if metric != "mean_row_average_precision":
        return summarize_ranking_metrics(labels, scores, row_indices, top_k)[metric]
    order = np.lexsort((-np.asarray(scores, dtype=float), row_indices))  # by row, best score first; stable on ties
    sorted_rows, sorted_labels = row_indices[order], labels[order]
    is_group_start = np.r_[True, sorted_rows[1:] != sorted_rows[:-1]]
    group_ids = np.cumsum(is_group_start) - 1
    group_starts = np.flatnonzero(is_group_start)
    rank_in_row = np.arange(len(order)) - group_starts[group_ids] + 1
    cumulative_hits = np.cumsum(sorted_labels)
    hits_before_group = np.r_[0, cumulative_hits][group_starts][group_ids]
    hits_so_far = cumulative_hits - hits_before_group
    precision_at_positives = np.where(sorted_labels, hits_so_far / rank_in_row, 0.0)
    positives_per_row = np.bincount(group_ids, weights=sorted_labels.astype(float))
    precision_sum_per_row = np.bincount(group_ids, weights=precision_at_positives)
    has_positive = positives_per_row > 0
    if not has_positive.any():
        return float("nan")
    return float((precision_sum_per_row[has_positive] / positives_per_row[has_positive]).mean())


def choose_ensemble_weights(
    validation_scores: dict[str, Sequence[np.ndarray]],
    validation_sets: Sequence[LabeledCandidates],
    selection_metric: str,
    top_k: int = 10,
    weight_step: float = 0.1,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Grid search over member weights (summing to 1) on the validation years; returns (best weights, all results)."""
    member_names = list(validation_scores)
    ranks = {name: [percentile_ranks(scores) for scores in validation_scores[name]] for name in member_names}
    steps = round(1 / weight_step)
    rows = []
    for parts in weight_grid(len(member_names), steps):
        weights = {name: part / steps for name, part in zip(member_names, parts)}
        metric = float(np.nanmean([
            selection_metric_value(
                labeled_set.labels,
                sum(weights[name] * ranks[name][set_position] for name in member_names),
                labeled_set.candidates.country_indices,
                selection_metric,
                top_k,
            )
            for set_position, labeled_set in enumerate(validation_sets)
        ]))
        rows.append({**weights, selection_metric: metric})
    search_table = pd.DataFrame(rows).sort_values(selection_metric, ascending=False, ignore_index=True)
    best_row = search_table.iloc[0]
    return {name: float(best_row[name]) for name in member_names}, search_table


class RankEnsemble:
    def __init__(
        self,
        members: dict[str, ExportRecommender],
        weights: dict[str, float],
        name: str = "rank_ensemble",
        agreement_weight: float = 0.0,
    ) -> None:
        self.weights = {member_name: weight for member_name, weight in weights.items() if weight > 0}
        self.members = {member_name: members[member_name] for member_name in self.weights}
        self.name = name
        self.agreement_weight = agreement_weight
        self.weight_search_table = pd.DataFrame()  # filled by the training code (all weight combinations tried)

    def fit(self, panel_view: RcaPanelView, training_sets, validation_sets=()) -> None:
        raise NotImplementedError("Train the members separately and choose the weights with choose_ensemble_weights().")

    def update(self, revealed_set: LabeledCandidates, panel_view: RcaPanelView, update_policy: UpdatePolicy) -> None:
        for member in self.members.values():
            member.update(revealed_set, panel_view, update_policy)

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        return self.combine({member_name: member.score(candidates, panel_view) for member_name, member in self.members.items()})

    def combine(self, member_scores: dict[str, np.ndarray]) -> np.ndarray:
        """Weighted average of percentile ranks (plus the agreement term); `member_scores`: each member's scores."""
        member_ranks = {member_name: percentile_ranks(member_scores[member_name]) for member_name in self.weights}
        mean_rank = sum(weight * member_ranks[member_name] for member_name, weight in self.weights.items())
        if self.agreement_weight <= 0:
            return mean_rank
        lowest_rank = np.min(np.vstack(list(member_ranks.values())), axis=0)
        return (1 - self.agreement_weight) * mean_rank + self.agreement_weight * lowest_rank

    def weight_table(self) -> pd.DataFrame:
        return pd.DataFrame({"member": list(self.weights), "weight": list(self.weights.values())})
