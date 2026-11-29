"""Computations behind the narrative of the exported notebook.

trade totals for the opening charts, the "comeback" statistics, and small helpers that turn
numbers into the result sentences printed under each hypothesis (so the text always matches the data).
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from Lib.candidates import build_labeled_sets
from Lib.rca_panel import COMPETITIVE_EXPORT_RCA_THRESHOLD, RcaPanel

COMEBACK_LOOKBACK_YEARS = 15


# ----- Opening charts -----


def exports_by_country_and_year(country_pair_trade: pd.DataFrame) -> pd.DataFrame:
    """Years x exporting countries: total exports to all partners (USD, current prices)."""
    return country_pair_trade.groupby(["year", "country_code"])["export_value"].sum().unstack("country_code", fill_value=0.0)


def trade_volume_series(exports_by_country: pd.DataFrame, excluded_codes: Iterable[str] = ()) -> pd.Series:
    """Total exports per year of every country except `excluded_codes`."""
    excluded = set(excluded_codes)
    kept_columns = [code for code in exports_by_country.columns if code not in excluded]
    return exports_by_country[kept_columns].sum(axis=1)


# ----- Comebacks: was the "new" export competitive at some point before? -----


def comeback_statistics(
    panel: RcaPanel,
    label_years: Sequence[int],
    horizon_years: int,
    minimum_value_usd: float,
    persistence_years: int,
    success_threshold: float = COMPETITIVE_EXPORT_RCA_THRESHOLD,
    lookback_years: int = COMEBACK_LOOKBACK_YEARS,
) -> pd.DataFrame:
    """Candidates split by whether the pair was competitive (RCA >= 1 / link >= $1m) in the years before.

    Uses only data up to each origin year to split, and the usual labels to count positives.
    """
    counts = {True: [0, 0], False: [0, 0]}  # is_comeback -> [candidates, positives]
    for labeled_set in build_labeled_sets(
        panel, label_years, horizon_years, minimum_value_usd, persistence_years, success_threshold
    ):
        origin_year = labeled_set.origin_year
        origin_view = panel.up_to(origin_year)
        pairs = (labeled_set.candidates.country_indices, labeled_set.candidates.product_indices)
        first_lookback_year = max(panel.first_year, origin_year - lookback_years)
        past_peak = np.zeros(len(labeled_set.labels))
        for year in range(first_lookback_year, origin_year):
            past_peak = np.maximum(past_peak, origin_view.rca(year)[pairs])
        is_comeback = past_peak >= COMPETITIVE_EXPORT_RCA_THRESHOLD
        for group in (True, False):
            counts[group][0] += int((is_comeback == group).sum())
            counts[group][1] += int(labeled_set.labels[is_comeback == group].sum())

    table = pd.DataFrame(
        {
            "group": [f"Competitive before (in the {lookback_years} years before)", "Never competitive in that window"],
            "candidates": [counts[True][0], counts[False][0]],
            "positives": [counts[True][1], counts[False][1]],
        }
    )
    table["positive_rate"] = table["positives"] / table["candidates"].clip(lower=1)
    table["share_of_candidates"] = table["candidates"] / table["candidates"].sum()
    table["share_of_positives"] = table["positives"] / max(table["positives"].sum(), 1)
    return table


# ----- Result sentences -----


def mean_metric(
    metrics_by_year: pd.DataFrame,
    model: str,
    update_policy: str,
    metric: str,
    label_years: Iterable[int],
    product_group: Optional[str] = None,
) -> float:
    rows = metrics_by_year[
        (metrics_by_year["model"] == model)
        & (metrics_by_year["update_policy"] == update_policy)
        & metrics_by_year["label_year"].isin(list(label_years))
    ]
    if product_group is not None:
        rows = rows[rows["product_group"] == product_group]
    return float(rows[metric].mean()) if len(rows) else float("nan")


def verdict(is_supported: Optional[bool]) -> str:
    if is_supported is None:
        return "**Unclear.**"
    return "**Supported.**" if is_supported else "**Not supported.**"


def verdict_word(is_supported: Optional[bool]) -> str:
    return "Unclear" if is_supported is None else ("Supported" if is_supported else "Not supported")


def show_markdown(text: str) -> None:
    from IPython.display import Markdown, display

    display(Markdown(text))


# ----- Why this target? Frequency and durability of alternative definitions -----


def success_definition_table(
    panel: RcaPanel,
    first_origin_year: int,
    last_origin_year: int,
    minimum_value_usd: float = 1e6,
    horizon_years: int = 3,
    variants: Optional[Sequence[tuple[float, int, int]]] = None,
) -> pd.DataFrame:
    """For (RCA threshold, horizon, years required) variants: successes per year and what happens two years later.

    Success = candidate at origin t (RCA < 0.5 in t-2..t) with RCA >= threshold in each of the last `years required`
    years up to t+horizon, and exports >= `minimum_value_usd` at t+horizon. Durability looks at the two years
    after the check year (analysis only).
    """
    if variants is None:
        variants = [(1.0, horizon_years, 1), (1.0, horizon_years, 2), (2.0, horizon_years, 1), (2.0, horizon_years, 2),
                    (3.0, horizon_years, 2), (4.0, horizon_years, 2), (2.0, horizon_years, 3), (2.0, horizon_years + 1, 3)]
    full_view = panel.up_to(panel.last_year)
    rows = []
    for threshold, horizon_years, required_years in variants:
        candidates = successes = kept_threshold = fell_back = 0
        origin_years = [year for year in range(first_origin_year, last_origin_year + 1)
                        if year - 2 >= panel.first_year and year + horizon_years + 2 <= panel.last_year]
        for origin_year in origin_years:
            is_candidate = np.all([full_view.rca(year) < 0.5 for year in range(origin_year - 2, origin_year + 1)], axis=0)
            check_year = origin_year + horizon_years
            success = is_candidate & (full_view.export_values(check_year) >= minimum_value_usd)
            for year in range(check_year - required_years + 1, check_year + 1):
                success &= full_view.rca(year) >= threshold
            later = [full_view.rca(year) for year in (check_year + 1, check_year + 2)]
            candidates += int(is_candidate.sum())
            successes += int(success.sum())
            kept_threshold += int((success & (later[0] >= threshold) & (later[1] >= threshold)).sum())
            fell_back += int((success & ((later[0] < 0.5) | (later[1] < 0.5))).sum())
        rows.append({
            "rca_threshold": threshold,
            "years_required": required_years,
            "horizon_years": horizon_years,
            "successes_per_year": successes / max(len(origin_years), 1),
            "base_rate": successes / max(candidates, 1),
            "kept_threshold_two_years_later": kept_threshold / max(successes, 1),
            "fell_back_below_half": fell_back / max(successes, 1),
        })
    return pd.DataFrame(rows)


# ----- Threshold decisions: trade-off, groups, countries, headline forecasts -----


def threshold_curve(
    forecasts: pd.DataFrame,
    row_groups: dict[str, Iterable[str]],
    label_years: Iterable[int],
    thresholds: Optional[Sequence[float]] = None,
    minimum_threshold: float = 0.01,
) -> pd.DataFrame:
    """Precision and recall of "predict when probability >= t" for a range of t, per group of rows.

    Works on saved forecasts: every row with probability >= `minimum_threshold` and every positive is saved,
    so counts are exact for thresholds at or above that floor.
    """
    rows_in_years = forecasts[forecasts["label_year"].isin(list(label_years))]
    if thresholds is None:
        top = float(rows_in_years["probability"].max())
        thresholds = np.unique(np.concatenate([np.linspace(minimum_threshold, top, 60), np.geomspace(minimum_threshold, top, 40)]))
    records = []
    for group_name, codes in row_groups.items():
        group_rows = rows_in_years[rows_in_years["row_code"].isin(set(codes))]
        positives = int(group_rows["happened"].sum())
        for threshold in thresholds:
            predicted = group_rows["probability"] >= threshold
            hits = int((predicted & group_rows["happened"]).sum())
            prediction_count = int(predicted.sum())
            records.append({
                "group": group_name, "threshold": float(threshold), "predictions": prediction_count, "hits": hits,
                "positives": positives,
                "precision": hits / prediction_count if prediction_count else float("nan"),
                "recall": hits / positives if positives else float("nan"),
            })
    return pd.DataFrame(records)


def decision_comparison(
    forecasts: pd.DataFrame,
    metrics_by_row: pd.DataFrame,
    model: str,
    update_policy: str,
    label_years: Iterable[int],
    top_k: int = 10,
) -> pd.DataFrame:
    """Fixed top-k lists per row vs the probability threshold: predictions, correct, precision, recall, rows covered."""
    label_years = list(label_years)
    rows = forecasts[forecasts["label_year"].isin(label_years)]
    positives = int(rows["happened"].sum())
    model_rows = metrics_by_row[(metrics_by_row["model"] == model) & (metrics_by_row["update_policy"] == update_policy)
                                & metrics_by_row["label_year"].isin(label_years)]
    top_k_predictions = int(np.minimum(top_k, model_rows["candidates"]).sum())
    top_k_hits = int((rows["happened"] & (rows["rank_within_row"] <= top_k)).sum())
    threshold_rows = rows[rows["predicted"]]
    years = max(len(label_years), 1)
    return pd.DataFrame([
        {"rule": f"Top-{top_k} list for every country", "predictions_per_year": top_k_predictions / years,
         "correct_per_year": top_k_hits / years, "precision": top_k_hits / max(top_k_predictions, 1),
         "recall": top_k_hits / max(positives, 1),
         "rows_with_predictions_per_year": model_rows.groupby("label_year")["row_code"].nunique().mean()},
        {"rule": "Probability above the threshold", "predictions_per_year": len(threshold_rows) / years,
         "correct_per_year": int(threshold_rows["happened"].sum()) / years,
         "precision": threshold_rows["happened"].mean() if len(threshold_rows) else float("nan"),
         "recall": int(threshold_rows["happened"].sum()) / max(positives, 1),
         "rows_with_predictions_per_year": threshold_rows.groupby("label_year")["row_code"].nunique().reindex(label_years, fill_value=0).mean()},
    ])


def country_threshold_table(
    forecasts: pd.DataFrame,
    metrics_by_row: pd.DataFrame,
    model: str,
    update_policy: str,
    label_years: Iterable[int],
) -> pd.DataFrame:
    """Per country: new exports, predictions, correct, precision, recall, and correct guesses expected by chance."""
    label_years = list(label_years)
    rows = forecasts[forecasts["label_year"].isin(label_years)]
    model_rows = metrics_by_row[(metrics_by_row["model"] == model) & (metrics_by_row["update_policy"] == update_policy)
                                & metrics_by_row["label_year"].isin(label_years)]
    per_country = rows.groupby("row_code").agg(
        new_exports=("happened", "sum"),
        predictions=("predicted", "sum"),
        correct=("predicted", lambda predicted: int((predicted & rows.loc[predicted.index, "happened"]).sum())),
    )
    chance = model_rows.assign(
        expected=model_rows["threshold_predictions"].fillna(0) * model_rows["positives"] / model_rows["candidates"]
    ).groupby("row_code")["expected"].sum()
    table = per_country.join(chance.rename("expected_by_chance"))
    table["precision"] = table["correct"] / table["predictions"].where(table["predictions"] > 0)
    table["recall"] = table["correct"] / table["new_exports"].where(table["new_exports"] > 0)
    return table.reset_index().rename(columns={"row_code": "country_code"}).sort_values(
        "new_exports", ascending=False, ignore_index=True)


def headline_forecast_table(
    metrics_by_year: pd.DataFrame,
    model: str,
    checks: Sequence[tuple[int, str]],
    horizon_years: int,
    group_column: Optional[str] = None,
) -> pd.DataFrame:
    """The headline forecasts: one row per (check year, update policy) [and group], with threshold and ranking metrics."""
    records = []
    for check_year, update_policy in checks:
        rows = metrics_by_year[(metrics_by_year["model"] == model) & (metrics_by_year["update_policy"] == update_policy)
                               & (metrics_by_year["label_year"] == check_year)]
        for _, row in rows.iterrows():
            records.append({
                **({group_column: row[group_column]} if group_column else {}),
                "made_in": check_year - horizon_years, "checked_in": check_year, "update_policy": update_policy,
                "candidates": row["candidates"], "positives": row["positives"],
                "predictions": row["threshold_predictions"], "correct": row["threshold_hits"],
                "precision": row["threshold_precision"], "recall": row["threshold_recall"], "f1": row["threshold_f1"],
                "base_rate": row["base_rate"],
                "precision_lift": row["threshold_precision"] / row["base_rate"] if row["base_rate"] else float("nan"),
                "mean_row_average_precision": row["mean_row_average_precision"], "global_auc": row["global_auc"],
            })
    return pd.DataFrame(records)
