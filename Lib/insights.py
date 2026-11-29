"""Numbers behind the report: world trade totals and what became of every new export (Lib/report.py draws them)."""
from __future__ import annotations

from typing import Iterable

import pandas as pd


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


# ----- Result sentences -----


# ----- Why this target? Frequency and durability of alternative definitions -----


# ----- Threshold decisions: trade-off, groups, countries, headline forecasts -----


def _as_bool(values: pd.Series) -> pd.Series:
    """True/False columns survive a CSV round trip as booleans, strings or 0/1; read all three the same way."""
    if values.dtype == bool:
        return values
    return values.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def new_export_outcomes(
    forecasts: pd.DataFrame,
    metrics_by_row: pd.DataFrame,
    label_years: Iterable[int],
    ranked_high_within: int = 50,
) -> pd.DataFrame:
    """What became of every new export, one row per country and check year.

    `forecasts` may mix update policies (e.g. test years frozen, later years refit): each row is matched to the
    metrics of its own model, policy and year. Columns: new_exports; predicted_correctly (in the predictions made);
    ranked_high_not_predicted (not predicted, but within the country's top `ranked_high_within` candidates);
    ranked_lower; predictions; candidates; expected_by_chance (correct guesses a random list of the same length
    per country would get: predictions x new exports / candidates).
    """
    rows = forecasts[forecasts["label_year"].isin(list(label_years))]
    happened, predicted = _as_bool(rows["happened"]), _as_bool(rows["predicted"])
    ranked_high = rows["rank_within_row"] <= ranked_high_within
    keys = ["model", "update_policy", "label_year", "row_code"]
    outcomes = rows[keys].assign(
        new_exports=happened,
        predicted_correctly=happened & predicted,
        ranked_high_not_predicted=happened & ~predicted & ranked_high,
        ranked_lower=happened & ~predicted & ~ranked_high,
        predictions=predicted,
    ).groupby(keys, as_index=False).sum()
    candidates = metrics_by_row[keys + ["candidates"]].drop_duplicates(keys)
    outcomes = outcomes.merge(candidates, on=keys, how="left")
    outcomes["expected_by_chance"] = outcomes["predictions"] * outcomes["new_exports"] / outcomes["candidates"]
    return outcomes


