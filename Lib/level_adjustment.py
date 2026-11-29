"""Stage 1 of a staged forecast: how many new exports (links) will a check year bring?

The ranking models decide *which* candidates are most likely; their probabilities are calibrated on the validation
years, so they assume the share of candidates that come true (the base rate) stays at its 2013-2014 level. In
reality it moves: new LNG links went from 2 a year (2003) to 61 (2011), new wheat links from 5 (2000) to 46 (2022).
Without an adjustment, the threshold lets through almost the same number of predictions every year.

Stage 1 forecasts the base rate of check year L from the rates of the check years known at the forecast date
(L - horizon and earlier), with one of three rules:
    none          keep the validation-years rate (no adjustment)
    recent_mean   mean rate of the last three known check years
    damped_trend  log-linear trend over the last six known years, extrapolated at half its slope (a damped trend,
                  Gardner & McKenzie 1985) and kept within half to twice the recent mean
The rule is chosen per section on check years before testing (leak-free): the one whose forecasts were closest to
the actual rates there. ("none" is judged as a rate fixed in an early calibration period, as in the pipeline.)

Stage 2 applies the forecast to every calibrated probability with the prior-shift correction (Saerens, Latinne &
Decaestecker 2002): the odds are multiplied by (expected rate / (1 - expected rate)) / (validation rate / (1 -
validation rate)). The ranking does not change; the probabilities, and so the number of candidates above the
threshold, follow the expected level.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

from Lib.candidates import build_labeled_sets, earliest_origin_year
from Lib.rca_panel import RcaPanel

LEVEL_RULES = ("none", "recent_mean", "damped_trend")
RECENT_YEARS = 3
TREND_YEARS = 6
TREND_DAMPING = 0.5
MINIMUM_KNOWN_YEARS = 3


def yearly_base_rates(
    panel: RcaPanel,
    label_years: Iterable[int],
    horizon_years: int,
    minimum_value_usd: float,
    persistence_years: int,
    success_threshold: float,
) -> pd.DataFrame:
    """Candidates, positives and base rate per check year (the rate of a year is only used once it is known)."""
    rows = []
    for labeled_set in build_labeled_sets(panel, label_years, horizon_years, minimum_value_usd, persistence_years, success_threshold):
        candidate_count = len(labeled_set.labels)
        positive_count = int(labeled_set.labels.sum())
        rows.append({"label_year": labeled_set.label_year, "candidates": candidate_count, "positives": positive_count,
                     "rate": positive_count / candidate_count if candidate_count else np.nan})
    return pd.DataFrame(rows)


def row_success_rates(
    panel: RcaPanel,
    label_years: Iterable[int],
    horizon_years: int,
    minimum_value_usd: float,
    persistence_years: int,
    success_threshold: float,
    lookback_check_years: int = 10,
    smoothing_candidates: float = 200.0,
) -> dict[int, np.ndarray]:
    """Stage 1 per row entity (Section 1: per country): for each check year, every country's expected success rate.

    The rate is the share of the country's candidates that came true in the check years known at the forecast date
    (up to label year - horizon, the last `lookback_check_years` of them), pulled towards the overall rate with
    `smoothing_candidates` pseudo-candidates, so that a small country with a lucky or unlucky year does not swing.
    The decision step multiplies it by the country's candidates and scales the countries to the yearly total of
    stage 1, so a country gets predictions in proportion to the new exports it can be expected to add.
    """
    label_years = list(label_years)
    row_count = panel.country_count
    first_check_year = earliest_origin_year(panel.first_year) + horizon_years
    needed = range(first_check_year, max(label_years) - horizon_years + 1)
    counts = {}
    for labeled_set in build_labeled_sets(panel, needed, horizon_years, minimum_value_usd, persistence_years, success_threshold):
        rows = labeled_set.candidates.country_indices
        counts[labeled_set.label_year] = (
            np.bincount(rows, minlength=row_count).astype(float),
            np.bincount(rows, weights=labeled_set.labels.astype(float), minlength=row_count),
        )
    rates = {}
    for label_year in label_years:
        known = [year for year in counts if label_year - horizon_years - lookback_check_years < year <= label_year - horizon_years]
        if not known:
            continue
        candidates = np.sum([counts[year][0] for year in known], axis=0)
        successes = np.sum([counts[year][1] for year in known], axis=0)
        overall = successes.sum() / max(candidates.sum(), 1.0)
        rates[label_year] = (successes + smoothing_candidates * overall) / (candidates + smoothing_candidates)
    return rates


def forecast_base_rate(rates: pd.Series, label_year: int, horizon_years: int, rule: str) -> Optional[float]:
    """Expected base rate of `label_year` from the rates known `horizon_years` earlier; None = no adjustment."""
    if rule == "none":
        return None
    known = rates[(rates.index <= label_year - horizon_years) & (rates > 0)].sort_index()
    if len(known) < MINIMUM_KNOWN_YEARS:
        return None
    recent_mean = float(known.iloc[-RECENT_YEARS:].mean())
    if rule == "recent_mean":
        return recent_mean
    if rule == "damped_trend":
        window = known.iloc[-TREND_YEARS:]
        slope, _ = np.polyfit(window.index.to_numpy(dtype=float), np.log(window.to_numpy()), 1)
        level = float(np.exp(np.log(window.to_numpy()).mean()))
        forecast = level * np.exp(TREND_DAMPING * slope * (label_year - window.index.to_numpy(dtype=float).mean()))
        return float(np.clip(forecast, 0.5 * recent_mean, 2.0 * recent_mean))
    raise ValueError(f"Unknown level rule {rule!r}; use one of {LEVEL_RULES}.")


def choose_level_rule(
    rates_by_series: dict[str, pd.Series], horizon_years: int, evaluation_years: Iterable[int]
) -> tuple[str, pd.DataFrame]:
    """The rule with the smallest mean absolute log error on `evaluation_years` (all before testing).

    "none" is judged as a fixed rate from an early calibration period (the first two known years), which is what
    the pipeline does with the validation years.
    """
    rows = []
    for series_name, rates in rates_by_series.items():
        rates = rates[rates > 0].sort_index()
        for label_year in evaluation_years:
            if label_year not in rates.index:
                continue
            known = rates[rates.index <= label_year - horizon_years]
            if len(known) < MINIMUM_KNOWN_YEARS:
                continue
            for rule in LEVEL_RULES:
                forecast = float(known.iloc[:2].mean()) if rule == "none" else forecast_base_rate(rates, label_year, horizon_years, rule)
                rows.append({"series": series_name, "label_year": label_year, "rule": rule,
                             "abs_log_error": abs(np.log(forecast) - np.log(rates.loc[label_year]))})
    errors = pd.DataFrame(rows)
    if errors.empty:
        return "none", pd.DataFrame(columns=["rule", "typical_error", "chosen"])
    summary = errors.groupby("rule", as_index=False)["abs_log_error"].mean()
    summary["typical_error"] = np.exp(summary["abs_log_error"]) - 1  # e.g. 0.3 = typically 30% off
    best_rule = str(summary.loc[summary["abs_log_error"].idxmin(), "rule"])
    summary["chosen"] = summary["rule"] == best_rule
    return best_rule, summary[["rule", "typical_error", "chosen"]]


def adjust_probabilities(probabilities: np.ndarray, reference_rate: float, expected_rate: Optional[float]) -> np.ndarray:
    """Prior-shift correction of calibrated probabilities from the reference base rate to the expected one."""
    if expected_rate is None or not np.isfinite(reference_rate) or reference_rate <= 0 or reference_rate >= 1:
        return probabilities
    expected_rate = float(np.clip(expected_rate, 1e-9, 1 - 1e-9))
    odds_factor = (expected_rate / (1 - expected_rate)) / (reference_rate / (1 - reference_rate))
    clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
    adjusted_odds = clipped / (1 - clipped) * odds_factor
    return adjusted_odds / (1 + adjusted_odds)
