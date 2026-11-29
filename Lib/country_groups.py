"""Country groups for evaluating Section 1 separately: developed markets (MSCI World) vs the rest of the world.

MSCI World covers the 23 countries MSCI classifies as Developed Markets (index factsheets of 2026):
Australia, Austria, Belgium, Canada, Denmark, Finland, France, Germany, Hong Kong, Ireland, Israel, Italy, Japan,
Netherlands, New Zealand, Norway, Portugal, Singapore, Spain, Sweden, Switzerland, the United Kingdom, the United States.
The classification is today's; it is used as a fixed label for every year (the list has been stable for years).
"""
from __future__ import annotations

import numpy as np

from Lib.rca_panel import RcaPanel

MSCI_WORLD_COUNTRY_CODES = (
    "AUS", "AUT", "BEL", "CAN", "DNK", "FIN", "FRA", "DEU", "HKG", "IRL", "ISR", "ITA",
    "JPN", "NLD", "NZL", "NOR", "PRT", "SGP", "ESP", "SWE", "CHE", "GBR", "USA",
)
ALL_COUNTRIES = "All countries"
MSCI_WORLD = "MSCI World (developed markets)"
REST_OF_WORLD = "Rest of the world"
LARGE_EXPORTERS = "Exports of at least $1bn a year (earlier scope)"


def large_exporter_mask(panel: RcaPanel, last_selection_year: int, minimum_average_exports_usd: float) -> np.ndarray:
    """The earlier Section 1 country rule: average exports of at least the minimum in the years up to the selection year."""
    yearly_totals = panel.export_values[: last_selection_year - panel.first_year + 1].sum(axis=2)  # years x countries
    return yearly_totals.mean(axis=0) >= minimum_average_exports_usd


def country_group_masks(panel: RcaPanel, last_selection_year: int, minimum_average_exports_usd: float) -> dict[str, np.ndarray]:
    """Boolean masks over the panel's countries, in display order."""
    codes = panel.country_codes.astype(str)
    is_msci_world = np.isin(codes, MSCI_WORLD_COUNTRY_CODES)
    return {
        ALL_COUNTRIES: np.ones(len(codes), dtype=bool),
        MSCI_WORLD: is_msci_world,
        REST_OF_WORLD: ~is_msci_world,
        LARGE_EXPORTERS: large_exporter_mask(panel, last_selection_year, minimum_average_exports_usd),
    }
