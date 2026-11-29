"""Ranking metrics per row entity (AUC, average precision, precision@k) and result tables.

"Row entity" = country in Task 1 (ranking products) and exporter in Task 3 (ranking importers).
Average precision (area under the precision-recall curve) is reported next to AUC because positives
are rare; Albora et al. (2023, Scientific Reports) recommend precision-based measures for this task.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from Lib.calibration import DecisionRule, calibration_bins, prediction_metrics, threshold_metrics, top_count_mask
from Lib.level_adjustment import adjust_probabilities
from Lib.shared_types import ForecastRecord


def area_under_roc_curve(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUC via the Mann-Whitney rank statistic (ties get average ranks); NaN if only one class is present."""
    labels = np.asarray(labels, dtype=bool)
    positive_count = int(labels.sum())
    negative_count = labels.size - positive_count
    if positive_count == 0 or negative_count == 0:
        return float("nan")
    ranks = rankdata(scores)
    positive_rank_sum = ranks[labels].sum()
    return float((positive_rank_sum - positive_count * (positive_count + 1) / 2) / (positive_count * negative_count))


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mean of the precision at the rank of every positive; NaN if there is no positive."""
    labels = np.asarray(labels, dtype=bool)
    if not labels.any():
        return float("nan")
    labels_in_score_order = labels[np.argsort(-np.asarray(scores, dtype=float), kind="stable")]
    hits_so_far = np.cumsum(labels_in_score_order)
    ranks_of_positives = np.flatnonzero(labels_in_score_order) + 1
    return float((hits_so_far[labels_in_score_order] / ranks_of_positives).mean())


def per_row_ranking_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    row_indices: np.ndarray,
    top_k: int = 10,
) -> pd.DataFrame:
    """One row per entity: AUC, average precision and precision of its top-k recommendations."""
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)

    # Group candidate positions by row entity without a pandas groupby (this runs every training epoch)
    order_by_row = np.argsort(row_indices, kind="stable")
    unique_row_indices, group_starts = np.unique(row_indices[order_by_row], return_index=True)
    group_ends = np.append(group_starts[1:], len(order_by_row))

    rows = []
    for row_index, group_start, group_end in zip(unique_row_indices, group_starts, group_ends):
        candidate_positions = order_by_row[group_start:group_end]
        row_labels = labels[candidate_positions]
        row_scores = scores[candidate_positions]
        top_k_positions = np.argsort(-row_scores, kind="stable")[:top_k]
        rows.append(
            {
                "row_index": int(row_index),
                "auc": area_under_roc_curve(row_labels, row_scores),
                "average_precision": average_precision(row_labels, row_scores),
                f"precision_at_{top_k}": float(row_labels[top_k_positions].mean()),
                "candidates": len(candidate_positions),
                "positives": int(row_labels.sum()),
            }
        )
    return pd.DataFrame(rows)


def summarize_ranking_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    row_indices: np.ndarray,
    top_k: int = 10,
) -> dict:
    """Headline numbers for one label year.

    mean_row_auc                : average over entities with at least one positive and one negative
    mean_row_average_precision  : average over entities with at least one positive
    mean_precision_at_k         : average over entities with at least one positive
    global_auc / global_average_precision : one ranking over all candidates
    base_rate                   : share of positives (= the average precision of random guessing)
    """
    per_row = per_row_ranking_metrics(labels, scores, row_indices, top_k)
    rows_with_positives = per_row[per_row["positives"] > 0]
    return {
        "mean_row_auc": float(per_row["auc"].mean(skipna=True)),
        "mean_row_average_precision": float(rows_with_positives["average_precision"].mean()),
        f"mean_precision_at_{top_k}": float(rows_with_positives[f"precision_at_{top_k}"].mean()),
        "global_auc": area_under_roc_curve(labels, scores),
        "global_average_precision": average_precision(labels, scores),
        "base_rate": float(np.mean(labels)) if len(labels) else float("nan"),
        "candidates": int(len(labels)),
        "positives": int(np.sum(labels)),
        "rows_evaluated": int(per_row["auc"].notna().sum()),
    }


def best_f1_over_thresholds(labels: np.ndarray, scores: np.ndarray) -> dict:
    """The best F1 over every cutoff of one ranking, with its precision and recall.

    This is how Albora et al. (2023) and Fessina et al. (2024) report F1: the threshold is chosen on the evaluated
    year itself, so it is an upper bound for a rule fixed in advance (ours is chosen on the validation years).
    Cutoffs only fall between different scores (tied candidates are all in or all out).
    """
    labels = np.asarray(labels, dtype=bool)
    positive_count = int(labels.sum())
    if positive_count == 0:
        return {"best_f1_any_threshold": float("nan"), "best_f1_precision": float("nan"), "best_f1_recall": float("nan")}
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    sorted_scores = np.asarray(scores, dtype=float)[order]
    hits = np.cumsum(labels[order])
    is_cutoff = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]  # last position of each block of tied scores
    prediction_counts = np.arange(1, len(order) + 1)[is_cutoff]
    hits = hits[is_cutoff]
    f1 = 2 * hits / (prediction_counts + positive_count)
    best = int(np.argmax(f1))
    return {"best_f1_any_threshold": float(f1[best]), "best_f1_precision": float(hits[best] / prediction_counts[best]),
            "best_f1_recall": float(hits[best] / positive_count)}


def mean_row_auc(labels: np.ndarray, scores: np.ndarray, row_indices: np.ndarray) -> float:
    """Shortcut used for early stopping."""
    return float(per_row_ranking_metrics(labels, scores, row_indices)["auc"].mean(skipna=True))


def records_to_tables(
    records: Sequence[ForecastRecord],
    model_name: str,
    update_policy: str,
    row_codes: np.ndarray,
    top_k: int = 10,
    decision_rule: Optional[DecisionRule] = None,
    expected_rates: Optional[dict] = None,
    budget_share: Optional[float] = None,
    row_groups: Optional[dict[str, np.ndarray]] = None,
    row_rates: Optional[dict] = None,
    recorded_budget_shares: Sequence[float] = (),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Turn walk-forward output into (metrics per label year, metrics per row entity and year, calibration bins,
    metrics per row group and year).

    With a decision rule, every year also gets the threshold metrics (predictions = probability >= threshold),
    every row entity its number of predictions and hits, and the calibration table the observed rate per
    probability band. `row_groups` (name -> boolean mask over the row entities, e.g. MSCI World countries) adds
    the same metrics computed on each group's candidates only (empty table without groups). `row_rates` (label year
    -> expected rate per row entity) splits a prediction budget over the row entities (Section 1: per country);
    `recorded_budget_shares` adds the predictions and hits of budgets of those sizes (e.g. 1x, 2x, 3x) for comparison.
    """
    yearly_rows, row_tables, calibration_tables, group_rows = [], [], [], []
    for record in records:
        run_columns = {"model": model_name, "update_policy": update_policy, "label_year": record.label_year}
        row_indices = record.candidates.country_indices
        yearly_metrics = summarize_ranking_metrics(record.labels, record.scores, row_indices, top_k)
        yearly_metrics.update(best_f1_over_thresholds(record.labels, record.scores))
        per_row = per_row_ranking_metrics(record.labels, record.scores, row_indices, top_k)
        predicted = None
        if decision_rule is not None:
            # Staged forecast: shift the calibrated probabilities to the base rate stage 1 expects for this year
            calibrated = decision_rule.probabilities(record.scores)
            expected_rate = (expected_rates or {}).get(record.label_year)
            row_rate = (row_rates or {}).get(record.label_year)
            probabilities = adjust_probabilities(calibrated, decision_rule.validation_base_rate, expected_rate)
            predicted, unadjusted_predicted = decision_masks(
                decision_rule, record.scores, probabilities, calibrated, expected_rate, budget_share, row_indices, row_rate
            )
            for share in recorded_budget_shares:
                share_mask, _ = decision_masks(decision_rule, record.scores, probabilities, calibrated, expected_rate,
                                               share, row_indices, row_rate)
                share_metrics = prediction_metrics(record.labels, share_mask)
                yearly_metrics[f"budget_{share:g}x_predictions"] = share_metrics["predictions"]
                yearly_metrics[f"budget_{share:g}x_hits"] = share_metrics["hits"]
            unadjusted = prediction_metrics(record.labels, unadjusted_predicted)
            threshold_rule = threshold_metrics(record.labels, probabilities, decision_rule.threshold)
            yearly_metrics.update({
                "expected_positives": expected_rate * len(record.labels) if expected_rate is not None else float("nan"),
                "unadjusted_predictions": unadjusted["predictions"], "unadjusted_hits": unadjusted["hits"],
                # the validation-chosen threshold (Section 2: precision first), for comparison with a budget
                "threshold_rule_predictions": threshold_rule["predictions"], "threshold_rule_hits": threshold_rule["hits"],
            })
            effective_threshold = float(probabilities[predicted].min()) if predicted.any() else float("nan")
            yearly_metrics.update({"threshold": decision_rule.threshold if budget_share is None else effective_threshold, **{
                f"threshold_{name}": value
                for name, value in prediction_metrics(record.labels, predicted).items()
            }})
            # What the plain F1 rule would have done (the same for Section 1, where F1 is the rule)
            yearly_metrics.update({
                f"f1_rule_{name}": value
                for name, value in threshold_metrics(record.labels, probabilities, decision_rule.reference_threshold).items()
                if name in ("predictions", "hits")
            })
            row_counts = pd.DataFrame({"row_index": row_indices, "predicted": predicted, "hit": predicted & record.labels})
            row_counts = row_counts.groupby("row_index", as_index=False).agg(
                threshold_predictions=("predicted", "sum"), threshold_hits=("hit", "sum"))
            per_row = per_row.merge(row_counts, on="row_index", how="left")
            calibration_tables.append(calibration_bins(record.labels, probabilities).assign(**run_columns))
        yearly_rows.append({**run_columns, **yearly_metrics})
        for group_name, group_mask in (row_groups or {}).items():
            group_rows.append({**run_columns, "country_group": group_name,
                               **group_metrics(record, per_row, group_mask, predicted, top_k)})
        per_row.insert(0, "row_code", row_codes[per_row["row_index"].to_numpy()])
        row_tables.append(per_row.assign(**run_columns))
    calibration = pd.concat(calibration_tables, ignore_index=True) if calibration_tables else pd.DataFrame()
    return pd.DataFrame(yearly_rows), pd.concat(row_tables, ignore_index=True), calibration, pd.DataFrame(group_rows)


def group_metrics(
    record: ForecastRecord, per_row: pd.DataFrame, group_mask: np.ndarray, predicted: Optional[np.ndarray], top_k: int
) -> dict:
    """The headline metrics on one group's candidates (rankings and predictions of the full run, cut to the group)."""
    in_group = group_mask[record.candidates.country_indices]
    labels, scores = record.labels[in_group], record.scores[in_group]
    group_per_row = per_row[group_mask[per_row["row_index"].to_numpy()]]
    rows_with_positives = group_per_row[group_per_row["positives"] > 0]
    metrics = {
        "countries": int(group_mask.sum()),
        "candidates": int(in_group.sum()),
        "positives": int(labels.sum()),
        "base_rate": float(labels.mean()) if labels.size else float("nan"),
        "global_auc": area_under_roc_curve(labels, scores),
        "global_average_precision": average_precision(labels, scores),
        "mean_row_auc": float(group_per_row["auc"].mean(skipna=True)) if len(group_per_row) else float("nan"),
        "mean_row_average_precision": float(rows_with_positives["average_precision"].mean()),
        f"mean_precision_at_{top_k}": float(rows_with_positives[f"precision_at_{top_k}"].mean()),
    }
    if predicted is not None:
        metrics.update({f"threshold_{name}": value for name, value in prediction_metrics(labels, predicted[in_group]).items()})
    return metrics


def forecast_table(
    records: Sequence[ForecastRecord],
    model_name: str,
    update_policy: str,
    row_codes: np.ndarray,
    column_codes: np.ndarray,
    keep_top_k_per_row: int = 10,
    keep_top_k_overall: int = 0,
    decision_rule: Optional[DecisionRule] = None,
    minimum_saved_probability: float = 0.01,
    expected_rates: Optional[dict] = None,
    budget_share: Optional[float] = None,
    row_rates: Optional[dict] = None,
) -> pd.DataFrame:
    """Forecast rows worth keeping for figures: every positive, every candidate at or above the saved-probability
    floor (or the threshold, if lower), the top-k per row and optionally the top-k overall.

    Columns: row_code, column_code, score, happened, rank_within_row, rank_overall, and with a decision rule
    also probability and predicted (probability >= threshold).
    """
    tables = []
    for record in records:
        predictions = pd.DataFrame(
            {
                "row_code": row_codes[record.candidates.country_indices],
                "column_code": column_codes[record.candidates.product_indices],
                "score": record.scores,
                "happened": record.labels,
            }
        )
        predictions["rank_within_row"] = predictions.groupby("row_code")["score"].rank(ascending=False, method="first")
        predictions["rank_overall"] = predictions["score"].rank(ascending=False, method="first")
        is_kept = predictions["happened"] | (predictions["rank_within_row"] <= keep_top_k_per_row)
        if keep_top_k_overall:
            is_kept |= predictions["rank_overall"] <= keep_top_k_overall
        if decision_rule is not None:
            calibrated = decision_rule.probabilities(record.scores)
            expected_rate = (expected_rates or {}).get(record.label_year)
            probabilities = adjust_probabilities(calibrated, decision_rule.validation_base_rate, expected_rate)
            predicted, _ = decision_masks(decision_rule, record.scores, probabilities, calibrated, expected_rate, budget_share,
                                          record.candidates.country_indices, (row_rates or {}).get(record.label_year))
            predictions["probability"] = probabilities
            predictions["predicted"] = predicted
            is_kept |= predictions["predicted"] | (predictions["probability"] >= min(minimum_saved_probability, decision_rule.threshold))
        tables.append(
            predictions[is_kept].assign(model=model_name, update_policy=update_policy, label_year=record.label_year)
        )
    return pd.concat(tables, ignore_index=True)


def decision_masks(
    decision_rule: DecisionRule,
    scores: np.ndarray,
    probabilities: np.ndarray,
    calibrated: np.ndarray,
    expected_rate: Optional[float],
    budget_share: Optional[float],
    row_indices: Optional[np.ndarray] = None,
    row_rate: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(predicted, predicted without stage 1) for one year's candidates.

    Threshold mode (budget_share None): probability >= the validation-chosen threshold.
    Budget mode: N = budget_share x expected positives (stage 1; without stage 1 the validation-years rate takes the
    place of the expected rate). Without `row_rate`: the N best candidates overall. With `row_rate` (expected rate per
    row entity, e.g. each country's past success rate): N is split over the rows in proportion to candidates x rate,
    and each row predicts its own best candidates.
    """
    if budget_share is None:
        return probabilities >= decision_rule.threshold, calibrated >= decision_rule.threshold
    reference_rate = decision_rule.validation_base_rate if np.isfinite(decision_rule.validation_base_rate) else 0.0
    rate = expected_rate if expected_rate is not None else reference_rate
    return (budget_mask(scores, int(round(budget_share * rate * len(scores))), row_indices, row_rate),
            budget_mask(scores, int(round(budget_share * reference_rate * len(scores))), row_indices, row_rate))


def allocate_budget(total: int, weights: np.ndarray, capacities: np.ndarray) -> np.ndarray:
    """Split `total` predictions over rows in proportion to `weights` (largest remainders get the rounding), at most
    `capacities` per row; what a full row cannot take goes to the others."""
    weights = np.asarray(weights, dtype=float)
    capacities = np.asarray(capacities, dtype=int)
    allocation = np.zeros(len(weights), dtype=int)
    remaining = int(min(total, capacities.sum()))
    active = (weights > 0) & (capacities > 0)
    while remaining > 0 and active.any():
        shares = np.where(active, remaining * weights / weights[active].sum(), 0.0)
        whole = np.floor(shares).astype(int)
        leftover = remaining - int(whole.sum())
        active_positions = np.flatnonzero(active)
        by_remainder = active_positions[np.argsort(-(shares - whole)[active_positions], kind="stable")]
        whole[by_remainder[:leftover]] += 1
        taken = np.minimum(whole, capacities - allocation)
        allocation += taken
        remaining -= int(taken.sum())
        active &= allocation < capacities
        if taken.sum() == 0:
            break
    return allocation


def budget_mask(scores: np.ndarray, count: int, row_indices: Optional[np.ndarray] = None,
                row_rate: Optional[np.ndarray] = None) -> np.ndarray:
    """The `count` best candidates overall, or, with `row_rate`, split over the rows (see decision_masks)."""
    if row_rate is None or row_indices is None:
        return top_count_mask(scores, count)
    row_count = max(int(row_indices.max()) + 1 if len(row_indices) else 0, len(row_rate))
    candidates_per_row = np.bincount(row_indices, minlength=row_count)
    rates = np.zeros(row_count)
    rates[: len(row_rate)] = np.nan_to_num(np.asarray(row_rate, dtype=float))
    weights = candidates_per_row * rates
    if weights.sum() <= 0:
        return top_count_mask(scores, count)
    allocation = allocate_budget(count, weights, candidates_per_row)
    order = np.lexsort((-np.asarray(scores, dtype=float), row_indices))  # by row, best score first
    sorted_rows = row_indices[order]
    group_starts = np.flatnonzero(np.r_[True, sorted_rows[1:] != sorted_rows[:-1]])
    group_ids = np.cumsum(np.r_[True, sorted_rows[1:] != sorted_rows[:-1]]) - 1
    rank_in_row = np.arange(len(order)) - group_starts[group_ids]  # 0 = the row's best candidate
    predicted = np.zeros(len(scores), dtype=bool)
    predicted[order] = rank_in_row < allocation[sorted_rows]
    return predicted


# ----- What random guessing would score (the honest reference for rare positives) -----


def expected_random_average_precision(candidates: np.ndarray, positives: np.ndarray) -> np.ndarray:
    """Exact expected average precision of a random ranking of N candidates with R positives.

    E[AP] = (H_N + (R - 1) / (N - 1) * (N - H_N)) / N, with H_N the N-th harmonic number
    (Bestgen 2015, "Exact expected average precision of the random baseline for system evaluation").
    With few positives this is well above the positive rate R / N: a single positive anywhere in the
    top few ranks already gives a high AP.
    """
    candidates = np.asarray(candidates, dtype=float)
    positives = np.asarray(positives, dtype=float)
    harmonic_numbers = np.log(candidates) + np.euler_gamma + 1.0 / (2.0 * candidates)  # accurate for N >= 10
    small = candidates < 10
    harmonic_numbers[small] = [np.sum(1.0 / np.arange(1, count + 1)) for count in candidates[small].astype(int)]
    return (harmonic_numbers + (positives - 1.0) / np.maximum(candidates - 1.0, 1.0) * (candidates - harmonic_numbers)) / candidates


def random_guessing_reference(metrics_by_row: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
    """Per label year (and product group in Task 3): what a random ranking scores on the same candidates.

    random_mean_row_average_precision : compare with mean_row_average_precision
    random_mean_precision_at_k        : compare with mean_precision_at_k (= mean positive rate per row)
    random_hits_in_row_top_k          : expected correct entries in all top-k lists together
    Rows without positives are left out, exactly as in the model metrics.
    """
    group_columns = [column for column in ("product_group",) if column in metrics_by_row]
    one_run = metrics_by_row.drop_duplicates(group_columns + ["label_year", "row_code"])
    one_run = one_run[one_run["positives"] > 0]
    positive_rates = one_run["positives"] / one_run["candidates"]
    one_run = one_run.assign(
        random_average_precision=expected_random_average_precision(one_run["candidates"], one_run["positives"]),
        random_precision_at_k=positive_rates,
        random_hits=np.minimum(top_k, one_run["candidates"]) * positive_rates,
    )
    return one_run.groupby(group_columns + ["label_year"], as_index=False).agg(
        random_mean_row_average_precision=("random_average_precision", "mean"),
        random_mean_precision_at_k=("random_precision_at_k", "mean"),
        random_hits_in_row_top_k=("random_hits", "sum"),
    )
