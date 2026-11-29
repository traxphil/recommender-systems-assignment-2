"""Year x row x column panels of trade values with a look-ahead guard.

Task 1 (new exports):   rows = countries, columns = products, `rca` = Balassa RCA.
Task 3 (new trade links): rows = exporters, columns = importers, `rca` = link strength
                          (flow value / link floor, so >= 1 means an established link).

All model code reads a panel through `up_to(year)`, which returns a view that refuses
to return anything after that year. This single guard prevents accidental look-ahead.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# A country "exports a product competitively" when its RCA is at least 1 (Balassa 1965)
COMPETITIVE_EXPORT_RCA_THRESHOLD = 1.0

OPTIONAL_ARRAY_NAMES = ("import_values", "partner_export_values", "allowed_pairs")


class LookAheadError(RuntimeError):
    """Raised when code asks for a year after the latest year a panel view is allowed to show."""


@dataclass(eq=False)
class RcaPanel:
    """Dense, read-only arrays indexed as [year, row, column].

    Optional arrays:
        import_values          [year, country, product]  imports (Task 1, customer-demand signal)
        partner_export_values  [year, country, country]  exports from row country to column country, all products
        allowed_pairs          [row, column]              False for pairs that can never be candidates
                                                          (e.g. a country trading with itself in Task 3)
    link_floor_usd: Task 3 link panels only, the smallest flow that can count as a link.
    link_share / link_share_basis: Task 3, share-based links: a flow counts as a link when it is at least
        link_share of the importer's imports of the product that year ("importer"), or of the importer's imports or
        the exporter's exports, whichever is smaller ("either"), and at least link_floor_usd.
    """

    years: np.ndarray
    country_codes: np.ndarray
    product_codes: np.ndarray
    export_values: np.ndarray
    rca: np.ndarray
    import_values: Optional[np.ndarray] = None
    partner_export_values: Optional[np.ndarray] = None
    allowed_pairs: Optional[np.ndarray] = None
    link_floor_usd: Optional[float] = None
    link_share: Optional[float] = None
    link_share_basis: str = "importer"

    def __post_init__(self) -> None:
        expected_shape = (len(self.years), len(self.country_codes), len(self.product_codes))
        if self.export_values.shape != expected_shape or self.rca.shape != expected_shape:
            raise ValueError(f"Arrays must have shape {expected_shape} (years, rows, columns).")
        if self.import_values is not None and self.import_values.shape != expected_shape:
            raise ValueError(f"import_values must have shape {expected_shape}.")
        expected_partner_shape = (len(self.years), len(self.country_codes), len(self.country_codes))
        if self.partner_export_values is not None and self.partner_export_values.shape != expected_partner_shape:
            raise ValueError(f"partner_export_values must have shape {expected_partner_shape}.")
        if self.allowed_pairs is not None and self.allowed_pairs.shape != expected_shape[1:]:
            raise ValueError(f"allowed_pairs must have shape {expected_shape[1:]}.")
        if not np.array_equal(self.years, np.arange(self.years[0], self.years[-1] + 1)):
            raise ValueError("Panel years must be consecutive.")
        for array in (self.export_values, self.rca, self.import_values, self.partner_export_values, self.allowed_pairs):
            if array is not None:
                array.setflags(write=False)

    def __deepcopy__(self, memo: dict) -> RcaPanel:
        # Read-only, so copied models can share one panel instead of duplicating it
        return self

    @property
    def first_year(self) -> int:
        return int(self.years[0])

    @property
    def last_year(self) -> int:
        return int(self.years[-1])

    @property
    def country_count(self) -> int:
        return len(self.country_codes)

    @property
    def product_count(self) -> int:
        return len(self.product_codes)

    def year_index(self, year: int) -> int:
        if not self.first_year <= year <= self.last_year:
            raise KeyError(f"Year {year} is outside the panel ({self.first_year}-{self.last_year}).")
        return year - self.first_year

    def up_to(self, latest_visible_year: int) -> RcaPanelView:
        if latest_visible_year > self.last_year:
            raise LookAheadError(f"The panel ends in {self.last_year}; cannot show data up to {latest_visible_year}.")
        return RcaPanelView(self, latest_visible_year)

    def save(self, file_path: Path) -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        optional_arrays = {
            array_name: getattr(self, array_name)
            for array_name in OPTIONAL_ARRAY_NAMES
            if getattr(self, array_name) is not None
        }
        np.savez_compressed(
            file_path,
            years=self.years,
            country_codes=self.country_codes.astype(str),
            product_codes=self.product_codes.astype(str),
            export_values=self.export_values,
            rca=self.rca,
            **optional_arrays,
        )

    @classmethod
    def load(cls, file_path: Path) -> RcaPanel:
        with np.load(file_path, allow_pickle=False) as stored_arrays:
            optional_arrays = {
                array_name: stored_arrays[array_name]
                for array_name in OPTIONAL_ARRAY_NAMES
                if array_name in stored_arrays.files
            }
            return cls(
                years=stored_arrays["years"],
                country_codes=stored_arrays["country_codes"],
                product_codes=stored_arrays["product_codes"],
                export_values=stored_arrays["export_values"],
                rca=stored_arrays["rca"],
                **optional_arrays,
            )


@dataclass(frozen=True, eq=False)
class RcaPanelView:
    """Read access to the panel that refuses every year after `latest_year`."""

    panel: RcaPanel
    latest_year: int

    def __post_init__(self) -> None:
        if self.latest_year < self.panel.first_year:
            raise ValueError(f"View must end at or after the first panel year ({self.panel.first_year}).")

    @property
    def first_year(self) -> int:
        return self.panel.first_year

    @property
    def country_count(self) -> int:
        return self.panel.country_count

    @property
    def product_count(self) -> int:
        return self.panel.product_count

    @property
    def country_codes(self) -> np.ndarray:
        return self.panel.country_codes

    @property
    def product_codes(self) -> np.ndarray:
        return self.panel.product_codes

    @property
    def allowed_pairs(self) -> Optional[np.ndarray]:
        return self.panel.allowed_pairs

    def up_to(self, latest_visible_year: int) -> RcaPanelView:
        if latest_visible_year > self.latest_year:
            raise LookAheadError(
                f"This view ends in {self.latest_year}; cannot widen it to {latest_visible_year}."
            )
        return RcaPanelView(self.panel, latest_visible_year)

    def _checked_year_index(self, year: int) -> int:
        if year > self.latest_year:
            raise LookAheadError(f"Requested {year}, but this view only shows data up to {self.latest_year}.")
        return self.panel.year_index(year)

    def rca(self, year: int) -> np.ndarray:
        """RCA (or link strength) matrix, rows x columns, for one year."""
        return self.panel.rca[self._checked_year_index(year)]

    def export_values(self, year: int) -> np.ndarray:
        """Export values in USD, rows x columns, for one year."""
        return self.panel.export_values[self._checked_year_index(year)]

    def import_values(self, year: int) -> np.ndarray:
        """Import values in USD, countries x products, for one year."""
        if self.panel.import_values is None:
            raise ValueError("This panel has no import values.")
        return self.panel.import_values[self._checked_year_index(year)]

    def partner_export_values(self, year: int) -> np.ndarray:
        """Total exports from row country to column country (all products) for one year."""
        if self.panel.partner_export_values is None:
            raise ValueError("This panel has no country-pair trade.")
        return self.panel.partner_export_values[self._checked_year_index(year)]

    def rca_window(self, first_year: int, last_year: int) -> np.ndarray:
        """RCA for an inclusive range of years, shape (years, rows, columns)."""
        first_index = self._checked_year_index(first_year)
        last_index = self._checked_year_index(last_year)
        return self.panel.rca[first_index : last_index + 1]

    def link_threshold(self, year: int) -> np.ndarray:
        """Task 3: the flow (USD) each exporter -> importer pair needs to count as a link in that year."""
        flows = self.export_values(year)
        return link_thresholds(flows[None], self.panel.link_floor_usd or 1e6, self.panel.link_share,
                               self.panel.link_share_basis)[0]

    def exports_competitively(self, year: int) -> np.ndarray:
        """Boolean matrix (rows x columns): RCA (or link strength) >= 1 in that year."""
        return self.rca(year) >= COMPETITIVE_EXPORT_RCA_THRESHOLD


def compute_rca(export_values: np.ndarray) -> np.ndarray:
    """Balassa RCA_cp = (X_cp / X_c) / (X_p / X_world), computed separately for every year.

    Source: Balassa (1965), "Trade Liberalisation and Revealed Comparative Advantage".
    """
    country_totals = export_values.sum(axis=2, keepdims=True)
    product_world_totals = export_values.sum(axis=1, keepdims=True)
    world_totals = export_values.sum(axis=(1, 2), keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        rca = (export_values / country_totals) / (product_world_totals / world_totals)
    return np.nan_to_num(rca, nan=0.0, posinf=0.0, neginf=0.0)


def scatter_to_dense(
    long_table: pd.DataFrame,
    row_column: str,
    column_column: str,
    value_column: str,
    row_codes: np.ndarray,
    column_codes: np.ndarray,
    first_year: int,
    last_year: int,
) -> np.ndarray:
    """Scatter a long (year, row, column, value) table into a dense [year, row, column] array.

    Rows whose codes are not in `row_codes` / `column_codes` are dropped.
    """
    in_scope = long_table[
        (long_table["year"] >= first_year)
        & (long_table["year"] <= last_year)
        & long_table[row_column].isin(row_codes)
        & long_table[column_column].isin(column_codes)
    ]
    dense_values = np.zeros((last_year - first_year + 1, len(row_codes), len(column_codes)))
    np.add.at(
        dense_values,
        (
            in_scope["year"].to_numpy() - first_year,
            pd.Categorical(in_scope[row_column], categories=row_codes).codes,
            pd.Categorical(in_scope[column_column], categories=column_codes).codes,
        ),
        in_scope[value_column].to_numpy(dtype=float),
    )
    return dense_values


def build_rca_panel(
    trade: pd.DataFrame,
    selected_country_codes: np.ndarray,
    first_year: int,
    last_year: int,
    country_pair_trade: Optional[pd.DataFrame] = None,
) -> RcaPanel:
    """Turn the tidy country x product x year table (and optional country-pair totals) into an RcaPanel.

    RCA uses world totals over *all* countries in the file; only afterwards are the selected
    countries kept, so dropping small economies does not distort anyone's RCA.
    """
    trade_in_period = trade[(trade["year"] >= first_year) & (trade["year"] <= last_year)]
    years = np.arange(first_year, last_year + 1)
    missing_years = sorted(set(years) - set(trade_in_period["year"].unique()))
    if missing_years:
        raise ValueError(f"The trade file has no rows for years {missing_years}.")

    all_country_codes = np.array(sorted(trade_in_period["country_code"].unique()), dtype=str)
    all_product_codes = np.array(sorted(trade_in_period["product_code"].unique()), dtype=str)

    export_values = scatter_to_dense(
        trade_in_period, "country_code", "product_code", "export_value",
        all_country_codes, all_product_codes, first_year, last_year,
    )
    rca = compute_rca(export_values)

    # Keep products the world exports in every year (RCA is undefined otherwise) and the selected countries
    is_kept_product = (export_values.sum(axis=1) > 0).all(axis=0)
    is_kept_country = np.isin(all_country_codes, selected_country_codes)
    if not is_kept_country.any():
        raise ValueError("None of the selected countries appear in the trade file.")
    kept_country_codes = all_country_codes[is_kept_country]
    kept_product_codes = all_product_codes[is_kept_product]

    import_values = None
    if "import_value" in trade_in_period.columns:
        import_values = scatter_to_dense(
            trade_in_period, "country_code", "product_code", "import_value",
            kept_country_codes, kept_product_codes, first_year, last_year,
        )

    partner_export_values = None
    if country_pair_trade is not None:
        partner_export_values = scatter_to_dense(
            country_pair_trade, "country_code", "partner_code", "export_value",
            kept_country_codes, kept_country_codes, first_year, last_year,
        )

    return RcaPanel(
        years=years,
        country_codes=kept_country_codes,
        product_codes=kept_product_codes,
        export_values=np.ascontiguousarray(export_values[:, is_kept_country][:, :, is_kept_product]),
        rca=np.ascontiguousarray(rca[:, is_kept_country][:, :, is_kept_product]),
        import_values=import_values,
        partner_export_values=partner_export_values,
    )


def build_link_panel(
    link_table: pd.DataFrame,
    country_codes: np.ndarray,
    first_year: int,
    last_year: int,
    link_floor_usd: float,
    partner_export_values: Optional[np.ndarray] = None,
    link_share: Optional[float] = None,
    link_share_basis: str = "importer",
) -> RcaPanel:
    """Exporter x importer panel for one product group (Task 3).

    `link_table` has columns year, exporter_code, importer_code, export_value.
    Link strength = flow / the pair's link threshold, so the Task 1 thresholds carry over directly:
    strength < 0.5 = clearly no link, strength >= 1 = established link. The threshold is link_floor_usd, or with
    link_share the larger of link_floor_usd and that share of the importer's (or the smaller side's) yearly total,
    which is known in the same year (no look-ahead).
    """
    # float32: with every country (~230) the link panels are 3.4x larger than over the Task 1 countries
    flow_values = scatter_to_dense(
        link_table, "exporter_code", "importer_code", "export_value",
        country_codes, country_codes, first_year, last_year,
    ).astype(np.float32)
    no_self_links = ~np.eye(len(country_codes), dtype=bool)
    return RcaPanel(
        years=np.arange(first_year, last_year + 1),
        country_codes=country_codes,
        product_codes=country_codes,
        export_values=flow_values,
        rca=(flow_values / link_thresholds(flow_values, link_floor_usd, link_share, link_share_basis)).astype(np.float32),
        partner_export_values=partner_export_values,
        allowed_pairs=no_self_links,
        link_floor_usd=link_floor_usd,
        link_share=link_share,
        link_share_basis=link_share_basis,
    )


def link_thresholds(flow_values: np.ndarray, link_floor_usd: float, link_share: Optional[float], basis: str) -> np.ndarray:
    """[year, exporter, importer] flow needed for a link: the floor, or max(floor, share x the importer's imports
    (basis "importer") or x the smaller of the importer's imports and the exporter's exports (basis "either"))."""
    if link_share is None:
        return np.full(flow_values.shape, link_floor_usd, dtype=np.float32)
    importer_totals = flow_values.sum(axis=1, keepdims=True)  # [year, 1, importer]
    if basis == "either":
        exporter_totals = flow_values.sum(axis=2, keepdims=True)  # [year, exporter, 1]
        reference = np.minimum(importer_totals, exporter_totals)
    elif basis == "importer":
        reference = np.broadcast_to(importer_totals, flow_values.shape)
    else:
        raise ValueError(f"Unknown link share basis {basis!r}; use 'importer' or 'either'.")
    return np.maximum(link_floor_usd, link_share * reference).astype(np.float32)
