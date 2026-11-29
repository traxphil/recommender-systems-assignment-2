"""External signals aligned to the trade panel: CEPII Gravity, the Global Sanctions Data Base, the World Uncertainty Index.

Everything is turned into yearly arrays over the panel's countries:
    country values [years, countries]            e.g. uncertainty, GDP per capita, WTO membership
    pair values    [years, countries, countries]  e.g. trade agreement in force, sanction active, distance

Look-ahead rule: a forecast made in year t may only read year t or earlier (ExternalSignalsView.up_to).
Features are read at the forecast year, and the latest forecast is made in 2021 (checked 2024), so the check years
2022-2024 never need external data. Years after a source ends, or gaps such as a missing GDP value, carry the last
known value forward, which uses only the past. Missing sources or countries are NaN, which the boosted trees handle natively.

Sources (place the downloads in Data/raw/external/, subfolders are searched too):
    Gravity_V*.csv   CEPII Gravity (Conte, Cotterlaz & Mayer 2022), Etalab 2.0 licence
    WUI_Data.xlsx    World Uncertainty Index (Ahir, Bloom & Furceri 2022)
    GSDB-R5_Dyadic.dta  Global Sanctions Data Base, release 5, sender-target-year version (Felbermayr et al. 2020)
    GSDB-FS_Dyadic.dta  GSDB Financial Sanctions, sender-target-year version (Yotov et al. 2026)
    (both on request; without the dyadic files, a GSDB case list in .csv / .xlsx is read instead)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from Lib.rca_panel import LookAheadError

GRAVITY_COLUMNS = (
    "year", "iso3_o", "iso3_d", "country_exists_o", "country_exists_d", "contig", "distw_harmonic", "dist",
    "comlang_off", "comcol", "col_dep_ever", "gdp_o", "gdpcap_o", "pop_o", "wto_o", "wto_d", "eu_o", "eu_d", "fta_wto",
)
GRAVITY_ROWS_PER_BATCH = 2_000_000
QUARTER_PATTERN = re.compile(r"^\s*(\d{4})\s*[qQ]\s*([1-4])\s*$")
ISO3_PATTERN = re.compile(r"^[A-Z]{3}$")


@dataclass
class ExternalSignals:
    years: np.ndarray
    country_codes: np.ndarray
    country_values: dict[str, np.ndarray] = field(default_factory=dict)
    pair_values: dict[str, np.ndarray] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)

    def __deepcopy__(self, memo: dict) -> "ExternalSignals":
        return self  # read-only after loading

    @property
    def first_year(self) -> int:
        return int(self.years[0])

    def up_to(self, latest_visible_year: int) -> "ExternalSignalsView":
        return ExternalSignalsView(self, latest_visible_year)

    def subset(self, country_codes: Sequence[str]) -> "ExternalSignals":
        """The same signals for a list of countries (in that order); every code must be among self.country_codes."""
        position = {code: index for index, code in enumerate(self.country_codes)}
        indices = np.array([position[code] for code in country_codes], dtype=int)
        return ExternalSignals(
            years=self.years, country_codes=np.asarray(country_codes),
            country_values={name: values[:, indices] for name, values in self.country_values.items()},
            pair_values={name: values[:, indices][:, :, indices] for name, values in self.pair_values.items()},
            sources=list(self.sources),
        )

    def save(self, file_path: Path) -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            file_path, years=self.years, country_codes=self.country_codes, sources=np.array(self.sources),
            **{f"country__{name}": values for name, values in self.country_values.items()},
            **{f"pair__{name}": values for name, values in self.pair_values.items()},
        )

    @classmethod
    def load(cls, file_path: Path) -> "ExternalSignals":
        stored = np.load(file_path, allow_pickle=False)
        return cls(
            years=stored["years"], country_codes=stored["country_codes"].astype(str),
            country_values={key[len("country__"):]: stored[key] for key in stored.files if key.startswith("country__")},
            pair_values={key[len("pair__"):]: stored[key] for key in stored.files if key.startswith("pair__")},
            sources=list(stored["sources"].astype(str)),
        )


@dataclass(frozen=True, eq=False)
class ExternalSignalsView:
    """Read access that refuses every year after `latest_year`."""

    signals: ExternalSignals
    latest_year: int

    def _index(self, year: int) -> int:
        if year > self.latest_year:
            raise LookAheadError(f"Requested {year}, but this view only shows external data up to {self.latest_year}.")
        return int(np.clip(year - self.signals.first_year, 0, len(self.signals.years) - 1))

    def country(self, name: str, year: int) -> np.ndarray:
        """[countries] values of one country-level signal (NaN if the source is missing)."""
        index = self._index(year)
        values = self.signals.country_values.get(name)
        return np.full(len(self.signals.country_codes), np.nan) if values is None else values[index]

    def pair(self, name: str, year: int) -> np.ndarray:
        """[countries, countries] values of one pair-level signal (row = origin / exporter / sanctioning side)."""
        index = self._index(year)
        values = self.signals.pair_values.get(name)
        country_count = len(self.signals.country_codes)
        return np.full((country_count, country_count), np.nan) if values is None else values[index]

    def has(self, name: str) -> bool:
        return name in self.signals.country_values or name in self.signals.pair_values


def _forward_fill_years(values: np.ndarray) -> np.ndarray:
    """Carry the last known value of each country (pair) forward in time (axis 0); earlier gaps stay NaN."""
    filled = values.copy()
    for year_index in range(1, filled.shape[0]):
        missing = np.isnan(filled[year_index])
        filled[year_index][missing] = filled[year_index - 1][missing]
    return filled


# ----- CEPII Gravity -----


def load_gravity(file_path: Path, country_codes: np.ndarray, years: np.ndarray) -> tuple[dict, dict]:
    """Country values (GDP, GDP per capita, population, WTO, EU) and pair values (agreements, distance, ties)."""
    position = {code: index for index, code in enumerate(country_codes)}
    year_count, country_count = len(years), len(country_codes)
    first_year = int(years[0])
    pair_names = ("trade_agreement", "both_wto", "contiguous", "log_distance", "common_language", "colonial_tie")
    country_names = ("log_gdp", "log_gdp_per_capita", "log_population", "wto_member", "eu_member")
    pair_values = {name: np.full((year_count, country_count, country_count), np.nan, dtype=np.float32) for name in pair_names}
    country_values = {name: np.full((year_count, country_count), np.nan, dtype=np.float32) for name in country_names}

    header = pd.read_csv(file_path, nrows=0).columns
    usecols = [column for column in GRAVITY_COLUMNS if column in header]
    for batch in pd.read_csv(file_path, usecols=usecols, chunksize=GRAVITY_ROWS_PER_BATCH, low_memory=False):
        batch = batch[(batch["year"] >= first_year) & (batch["year"] <= years[-1])]
        if "country_exists_o" in batch:
            batch = batch[(batch["country_exists_o"] == 1) & (batch["country_exists_d"] == 1)]
        batch = batch[batch["iso3_o"].isin(position) & batch["iso3_d"].isin(position)]
        if batch.empty:
            continue
        year_index = (batch["year"].to_numpy() - first_year).astype(int)
        origin = batch["iso3_o"].map(position).to_numpy()
        destination = batch["iso3_d"].map(position).to_numpy()

        def column(name: str) -> np.ndarray:
            return batch[name].to_numpy(dtype=float) if name in batch else np.full(len(batch), np.nan)

        both_eu = column("eu_o") * column("eu_d")
        pair_values["trade_agreement"][year_index, origin, destination] = np.fmax(column("fta_wto"), both_eu)
        pair_values["both_wto"][year_index, origin, destination] = column("wto_o") * column("wto_d")
        pair_values["contiguous"][year_index, origin, destination] = column("contig")
        distance = np.where(np.isnan(column("distw_harmonic")), column("dist"), column("distw_harmonic"))
        pair_values["log_distance"][year_index, origin, destination] = np.log1p(distance)
        pair_values["common_language"][year_index, origin, destination] = column("comlang_off")
        pair_values["colonial_tie"][year_index, origin, destination] = np.fmax(column("comcol"), column("col_dep_ever"))
        # Country values come from the origin side of each row
        country_values["log_gdp"][year_index, origin] = np.log1p(column("gdp_o"))
        country_values["log_gdp_per_capita"][year_index, origin] = np.log1p(column("gdpcap_o"))
        country_values["log_population"][year_index, origin] = np.log1p(column("pop_o"))
        country_values["wto_member"][year_index, origin] = column("wto_o")
        country_values["eu_member"][year_index, origin] = column("eu_o")

    for values in list(pair_values.values()) + list(country_values.values()):
        values[:] = _forward_fill_years(values)
    for name in ("trade_agreement", "both_wto", "contiguous", "common_language", "colonial_tie"):
        diagonal = np.arange(country_count)
        pair_values[name][:, diagonal, diagonal] = np.nan
    return country_values, pair_values


# ----- World Uncertainty Index -----


def _with_detected_header(sheet: pd.DataFrame, header_search_rows: int = 10) -> pd.DataFrame:
    """Use the first row (of the first few) that holds many ISO3 codes as the header; title rows above it are dropped."""
    for row_position in range(min(header_search_rows, len(sheet))):
        cells = [str(cell).strip() for cell in sheet.iloc[row_position]]
        if sum(bool(ISO3_PATTERN.match(cell)) for cell in cells) >= 20:
            body = sheet.iloc[row_position + 1:].reset_index(drop=True)
            body.columns = cells
            return body.loc[:, ~pd.Index(cells).duplicated()]  # repeated headers (e.g. empty cells) would break lookups
    return sheet


def _quarterly_country_table(sheet: pd.DataFrame) -> Optional[pd.DataFrame]:
    """A sheet with one row per quarter ("1990q1") and one column per ISO3 country, as years x countries means."""
    sheet = _with_detected_header(sheet)
    if sheet.empty:
        return None
    quarter_column = next(
        (column for column in sheet.columns
         if sheet[column].astype(str).str.match(QUARTER_PATTERN.pattern).mean() > 0.5), None
    )
    iso_columns = [column for column in sheet.columns if isinstance(column, str) and ISO3_PATTERN.match(column.strip())]
    if quarter_column is None or len(iso_columns) < 20:
        return None
    years = sheet[quarter_column].astype(str).str.extract(QUARTER_PATTERN.pattern)[0].astype(float)
    table = sheet[iso_columns].apply(pd.to_numeric, errors="coerce")
    table.columns = [column.strip() for column in table.columns]
    table = table.loc[:, ~table.columns.duplicated()].assign(year=years).dropna(subset=["year"])
    return table.groupby("year").mean()


# WUI_Data.xlsx tabs (described in its tab T0): T6 = country WUI, 3-quarter weighted moving average (the authors'
# preferred country-level measure), T2 = the same without smoothing, T8 = World Trade Uncertainty by country.
# T3-T5 hold word and page counts and are never used.
UNCERTAINTY_SHEETS = {"uncertainty": ("T6", "T2"), "trade_uncertainty": ("T8",)}


def load_world_uncertainty(file_path: Path, country_codes: np.ndarray, years: np.ndarray) -> dict:
    """Annual means of the quarterly country WUI and World Trade Uncertainty Index, plus their 3-year changes."""
    workbook = pd.read_excel(file_path, sheet_name=None, header=None)
    country_values = {}
    for kind, sheet_names in UNCERTAINTY_SHEETS.items():
        table = next(
            (table for table in (_quarterly_country_table(workbook[name]) for name in sheet_names if name in workbook)
             if table is not None), None
        )
        if table is None:
            print(f"  WUI workbook: none of the tabs {sheet_names} has the expected layout; {kind} is skipped.")
            continue
        annual = table.reindex(index=years.astype(float), columns=list(country_codes)).to_numpy(dtype=np.float32)
        country_values[kind] = annual
        # Change over three years (a rising-uncertainty signal), using only past years
        change = np.full_like(annual, np.nan)
        change[3:] = annual[3:] - annual[:-3]
        country_values[f"{kind}_change_3y"] = change
    return country_values


# ----- Global Sanctions Data Base -----

COUNTRY_NAME_ALIASES = {
    "united states of america": "USA", "usa": "USA", "us": "USA", "united kingdom": "GBR", "uk": "GBR",
    "russian federation": "RUS", "russia": "RUS", "iran": "IRN", "iran, islamic republic of": "IRN",
    "north korea": "PRK", "korea, north": "PRK", "democratic people's republic of korea": "PRK",
    "south korea": "KOR", "korea, south": "KOR", "republic of korea": "KOR", "syria": "SYR", "syrian arab republic": "SYR",
    "venezuela": "VEN", "bolivia": "BOL", "vietnam": "VNM", "viet nam": "VNM", "laos": "LAO", "burma": "MMR",
    "myanmar": "MMR", "congo, democratic republic": "COD", "democratic republic of the congo": "COD", "drc": "COD",
    "congo": "COG", "ivory coast": "CIV", "cote d'ivoire": "CIV", "côte d'ivoire": "CIV", "tanzania": "TZA",
    "taiwan": "TWN", "czech republic": "CZE", "czechia": "CZE", "turkey": "TUR", "türkiye": "TUR", "moldova": "MDA",
    "macedonia": "MKD", "north macedonia": "MKD", "yugoslavia": "SRB", "serbia and montenegro": "SRB",
}


def _iso3_lookup(country_metadata: pd.DataFrame) -> dict[str, str]:
    lookup = {str(name).lower(): code for name, code in zip(country_metadata["country_name"], country_metadata["country_code"])}
    lookup.update({code.lower(): code for code in country_metadata["country_code"]})
    lookup.update(COUNTRY_NAME_ALIASES)
    return lookup


def _read_any_table(file_path: Path) -> pd.DataFrame:
    suffix = file_path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(file_path)
    if suffix == ".dta":
        return pd.read_stata(file_path)
    return pd.read_csv(file_path, encoding_errors="replace")


def _find_column(table: pd.DataFrame, *patterns: str) -> Optional[str]:
    for pattern in patterns:
        for column in table.columns:
            if re.search(pattern, str(column), re.IGNORECASE):
                return column
    return None


def load_sanctions(
    file_path: Path, country_codes: np.ndarray, years: np.ndarray, country_metadata: pd.DataFrame,
    eu_member: Optional[np.ndarray] = None,
) -> tuple[dict, dict]:
    """Pair value "sanction_active" [year, sanctioning, sanctioned] and country counts of sanctions faced / imposed.

    Case files (one row per case with begin / end years): a sanction counts in year t when it began in or before t
    and had not ended before t (ongoing cases have no end). Dyadic files (one row per sender, target and year) are
    read as they are. Countries are matched by ISO3 code or by name; "EU" senders expand to the EU members of that
    year (from CEPII Gravity). Cases with senders that are not countries (e.g. the UN) still count as sanctions faced.
    If the file has a trade-sanction indicator, "trade_sanction_active" repeats the pair value for those cases only.
    """
    table = _read_any_table(file_path)
    sanctioned_column = _find_column(table, r"^sanctioned_state(_iso3)?$", r"sanctioned", r"target")
    sanctioning_column = _find_column(table, r"^sanctioning_state(_iso3)?$", r"sanctioning", r"sender")
    begin_column = _find_column(table, r"^begin$", r"begin|start")
    end_column = _find_column(table, r"^end$", r"\bend\b|end_year|termination")
    year_column = None if begin_column is not None else _find_column(table, r"^year$")
    trade_column = _find_column(table, r"^trade$")
    if sanctioned_column is None or sanctioning_column is None or (begin_column is None and year_column is None):
        raise ValueError(f"Unrecognised sanctions file layout: {list(table.columns)[:20]}")

    lookup = _iso3_lookup(country_metadata)
    position = {code: index for index, code in enumerate(country_codes)}
    year_count, country_count = len(years), len(country_codes)
    first_year, last_year = int(years[0]), int(years[-1])
    sanction_active = np.zeros((year_count, country_count, country_count), dtype=np.float32)
    trade_sanction_active = np.zeros_like(sanction_active)
    cases_faced = np.zeros((year_count, country_count), dtype=np.float32)

    def positions_of(cell, year_index: int) -> list[int]:
        """Panel positions named in one cell: the whole text first, then its parts split on ; / | and commas."""
        def resolve(name: str) -> Optional[list[int]]:
            name = name.strip().strip('"').lower()
            if name in ("eu", "european union", "eec", "european community"):
                return [] if eu_member is None else list(np.flatnonzero(eu_member[year_index] == 1))
            code = lookup.get(name)
            return None if code is None else ([position[code]] if code in position else [])

        whole = resolve(str(cell))
        if whole is not None:
            return whole
        found = []
        for part in re.split(r"[;/|]", str(cell)):
            resolved = resolve(part)
            if resolved is None:
                resolved = [index for piece in part.split(",") for index in (resolve(piece) or [])]
            found += resolved
        return found

    for _, case in table.iterrows():
        if year_column is not None:
            year = pd.to_numeric(case[year_column], errors="coerce")
            active_years = [] if np.isnan(year) else [int(year)]
        else:
            begin = pd.to_numeric(case[begin_column], errors="coerce")
            end = pd.to_numeric(case[end_column], errors="coerce") if end_column is not None else np.nan
            if np.isnan(begin):
                continue
            end = last_year if np.isnan(end) else end
            active_years = range(max(int(begin), first_year), min(int(end), last_year) + 1)
        is_trade = trade_column is not None and pd.to_numeric(case[trade_column], errors="coerce") == 1
        for year in active_years:
            if not first_year <= year <= last_year:
                continue
            year_index = year - first_year
            targets = positions_of(case[sanctioned_column], year_index)
            senders = positions_of(case[sanctioning_column], year_index)
            cases_faced[year_index, targets] += 1
            for sender in senders:
                for target in targets:
                    if sender != target:
                        sanction_active[year_index, sender, target] = 1.0
                        if is_trade:
                            trade_sanction_active[year_index, sender, target] = 1.0

    pair_values = {"sanction_active": sanction_active}
    if trade_column is not None:
        pair_values["trade_sanction_active"] = trade_sanction_active
    country_values = {
        "sanctions_faced": np.log1p(cases_faced),
        "sanctioning_countries": np.log1p(sanction_active.sum(axis=1)),
        "sanctions_imposed": np.log1p(sanction_active.sum(axis=2)),
    }
    return country_values, pair_values


def _dyadic_positions(table: pd.DataFrame, country_codes: np.ndarray, years: np.ndarray):
    """Rows of a GSDB dyadic file that fall on panel countries and years: (year index, sender, target, row mask)."""
    position = {code: index for index, code in enumerate(country_codes)}
    year = _year_numbers(table)
    is_kept = (
        table["sanctioning_state_iso3"].isin(position) & table["sanctioned_state_iso3"].isin(position)
        & (year >= years[0]) & (year <= years[-1])
        & (table["sanctioning_state_iso3"] != table["sanctioned_state_iso3"])
    ).to_numpy()
    kept = table[is_kept]
    return (
        (year[is_kept].to_numpy() - int(years[0])).astype(int),
        kept["sanctioning_state_iso3"].map(position).to_numpy(),
        kept["sanctioned_state_iso3"].map(position).to_numpy(),
        kept,
    )


def _year_numbers(table: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(table["year"]).dt.year if not np.issubdtype(table["year"].dtype, np.number) else table["year"]


def _consecutive_years_in_force(
    table: pd.DataFrame, is_set: np.ndarray, country_codes: np.ndarray, years: np.ndarray
) -> np.ndarray:
    """[year, sender, target]: for how many consecutive years up to that year the measure has been in force.

    Counted over the whole database (from 1950), so a ban imposed before the panel starts counts its full length:
    an embargo in force since 1962 is 33 years old in 1995. 0 where it is not in force.
    """
    position = {code: index for index, code in enumerate(country_codes)}
    year = _year_numbers(table).to_numpy()
    senders = table["sanctioning_state_iso3"].map(position)
    targets = table["sanctioned_state_iso3"].map(position)
    keep = np.asarray(is_set) & senders.notna().to_numpy() & targets.notna().to_numpy() & (year <= years[-1])
    keep &= (senders != targets).to_numpy()
    country_count = len(country_codes)
    first_year = min(int(year[keep].min()) if keep.any() else int(years[0]), int(years[0]))
    in_force = np.zeros((int(years[-1]) - first_year + 1, country_count, country_count), dtype=bool)
    in_force[year[keep] - first_year, senders[keep].astype(int).to_numpy(), targets[keep].astype(int).to_numpy()] = True
    run_length = np.zeros((country_count, country_count), dtype=np.float32)
    durations = np.zeros((len(years), country_count, country_count), dtype=np.float32)
    for offset in range(in_force.shape[0]):
        run_length = (run_length + 1.0) * in_force[offset]
        if first_year + offset >= years[0]:
            durations[first_year + offset - int(years[0])] = run_length
    return durations


def load_sanctions_dyadic(
    release_file: Path, financial_file: Optional[Path], country_codes: np.ndarray, years: np.ndarray
) -> tuple[dict, dict]:
    """Sanctions in force per sender, target and year, from the dyadic GSDB files.

    Pair values [year, sender, target] (1 = in force that year):
        sanction_active             any sanction (also arms embargoes, travel bans, asset freezes of individuals)
        trade_sanction_active       a trade sanction
        import_restriction          the sender restricts imports *from* the target (imp_part or imp_compl)
        export_restriction          the sender restricts its exports *to* the target (exp_part or exp_compl)
        complete_import_ban         the sender bans *all* imports from the target (imp_compl), e.g. US on Iran
        complete_export_ban         the sender bans *all* exports to the target (exp_compl)
        partial_import_restriction  some goods only (imp_part)
        partial_export_restriction  some goods only (exp_part), e.g. dual-use goods; most trade sanctions are of this kind
        complete_import_ban_years / complete_export_ban_years   consecutive years in force (0 = not in force)
        financial_sanction_active   a financial sanction (GSDB-R5 indicator)
        payment_restriction         restrictions on payment infrastructure, e.g. exclusion from SWIFT (GSDB-FS)
    Country values: log(1 + number of senders) per kind, and how many countries a country sanctions.
    Coalition senders (EU, UN) are already expanded to their member states in the dyadic files.
    """
    shape = (len(years), len(country_codes), len(country_codes))
    indicator_names = (
        "sanction_active", "trade_sanction_active", "import_restriction", "export_restriction",
        "complete_import_ban", "complete_export_ban", "partial_import_restriction", "partial_export_restriction",
        "financial_sanction_active",
    )
    pair_values = {name: np.zeros(shape, dtype=np.float32) for name in indicator_names}
    release = pd.read_stata(release_file)
    year_index, sender, target, kept = _dyadic_positions(release, country_codes, years)
    trade_description = kept["descr_trade"].fillna("").astype(str)
    indicators = {
        "sanction_active": np.ones(len(kept), dtype=bool),
        "trade_sanction_active": kept["trade"].to_numpy() == 1,
        "import_restriction": trade_description.str.contains("imp_").to_numpy(),
        "export_restriction": trade_description.str.contains("exp_").to_numpy(),
        "complete_import_ban": trade_description.str.contains("imp_compl").to_numpy(),
        "complete_export_ban": trade_description.str.contains("exp_compl").to_numpy(),
        "partial_import_restriction": trade_description.str.contains("imp_part").to_numpy(),
        "partial_export_restriction": trade_description.str.contains("exp_part").to_numpy(),
        "financial_sanction_active": kept["financial"].to_numpy() == 1,
    }
    for name, is_set in indicators.items():
        pair_values[name][year_index[is_set], sender[is_set], target[is_set]] = 1.0
    # A ban counts as complete in a year if any sanction case imposes it; a partial restriction in another case of the
    # same pair and year does not weaken it
    for direction in ("import", "export"):
        pair_values[f"partial_{direction}_restriction"] *= 1.0 - pair_values[f"complete_{direction}_ban"]
    all_descriptions = release["descr_trade"].fillna("").astype(str)
    for direction, code in (("import", "imp_compl"), ("export", "exp_compl")):
        pair_values[f"complete_{direction}_ban_years"] = _consecutive_years_in_force(
            release, all_descriptions.str.contains(code).to_numpy(), country_codes, years
        )

    if financial_file is not None:
        financial = pd.read_stata(financial_file)
        year_index, sender, target, kept = _dyadic_positions(financial, country_codes, years)
        is_set = kept["fin_payment_infra"].to_numpy() == 1 if "fin_payment_infra" in kept else np.zeros(len(kept), dtype=bool)
        pair_values["payment_restriction"] = np.zeros(shape, dtype=np.float32)
        pair_values["payment_restriction"][year_index[is_set], sender[is_set], target[is_set]] = 1.0

    country_values = {
        "sanctions_faced": np.log1p(pair_values["sanction_active"].sum(axis=1)),
        "trade_sanctions_faced": np.log1p(pair_values["trade_sanction_active"].sum(axis=1)),
        "import_restrictions_faced": np.log1p(pair_values["import_restriction"].sum(axis=1)),
        "complete_import_bans_faced": np.log1p(pair_values["complete_import_ban"].sum(axis=1)),
        "financial_sanctions_faced": np.log1p(pair_values["financial_sanction_active"].sum(axis=1)),
        "sanctions_imposed": np.log1p(pair_values["sanction_active"].sum(axis=2)),
    }
    if "payment_restriction" in pair_values:
        country_values["payment_restrictions_faced"] = np.log1p(pair_values["payment_restriction"].sum(axis=1))
    return country_values, pair_values


# ----- Finding the files -----


def find_external_files(external_directory: Path) -> dict[str, Path]:
    """The file used for each source (subfolders included); sources without a file are left out.

    Keys: cepii_gravity, world_uncertainty_index, global_sanctions_database (dyadic release, or a case list as
    fallback, key global_sanctions_case_list), gsdb_financial_sanctions.
    """
    if not external_directory.exists():
        return {}

    def first(pattern: str, condition=lambda path: True) -> Optional[Path]:
        matches = sorted(path for path in external_directory.rglob(pattern)
                         if condition(path) and not path.name.startswith("._") and "__MACOSX" not in path.parts)
        return matches[-1] if matches else None

    found = {
        "cepii_gravity": first("Gravity_V*.csv"),
        "world_uncertainty_index": first("WUI_Data.xlsx"),
        "global_sanctions_database": first("GSDB*Dyadic*.dta", lambda path: "FS" not in path.name.upper().replace("GSDB", "")),
        "gsdb_financial_sanctions": first("GSDB*FS*Dyadic*.dta"),
    }
    if found["global_sanctions_database"] is None:
        found["global_sanctions_case_list"] = first(
            "GSDB*", lambda path: path.suffix.lower() in (".csv", ".xlsx", ".xls") and "FS" not in path.name.upper().replace("GSDB", "")
        )
    return {source: path for source, path in found.items() if path is not None}


# ----- Everything together -----


def build_external_signals(
    country_codes: np.ndarray,
    years: np.ndarray,
    country_metadata: pd.DataFrame,
    external_directory: Path,
) -> Optional[ExternalSignals]:
    """Load every source that is present; returns None if none is."""
    signals = ExternalSignals(years=np.asarray(years), country_codes=np.asarray(country_codes))
    files = find_external_files(external_directory)
    if "cepii_gravity" in files:
        print(f"External data: CEPII Gravity ({files['cepii_gravity'].name}) ...")
        country_values, pair_values = load_gravity(files["cepii_gravity"], signals.country_codes, signals.years)
        signals.country_values.update(country_values)
        signals.pair_values.update(pair_values)
        signals.sources.append("cepii_gravity")
    if "world_uncertainty_index" in files:
        print("External data: World Uncertainty Index ...")
        signals.country_values.update(load_world_uncertainty(files["world_uncertainty_index"], signals.country_codes, signals.years))
        signals.sources.append("world_uncertainty_index")
    if "global_sanctions_database" in files:
        financial_file = files.get("gsdb_financial_sanctions")
        print(f"External data: Global Sanctions Data Base ({files['global_sanctions_database'].name}"
              + (f" + {financial_file.name}" if financial_file else "") + ") ...")
        country_values, pair_values = load_sanctions_dyadic(
            files["global_sanctions_database"], financial_file, signals.country_codes, signals.years
        )
        signals.country_values.update(country_values)
        signals.pair_values.update(pair_values)
        signals.sources.append("global_sanctions_database")
        if financial_file is not None:
            signals.sources.append("gsdb_financial_sanctions")
    elif "global_sanctions_case_list" in files:
        print(f"External data: Global Sanctions Data Base case list ({files['global_sanctions_case_list'].name}) ...")
        country_values, pair_values = load_sanctions(
            files["global_sanctions_case_list"], signals.country_codes, signals.years, country_metadata,
            eu_member=signals.country_values.get("eu_member"),
        )
        signals.country_values.update(country_values)
        signals.pair_values.update(pair_values)
        signals.sources.append("global_sanctions_case_list")
    return signals if signals.sources else None


SIGNAL_DESCRIPTIONS = {
    # name: (readable label, source)
    "log_gdp": ("GDP (log)", "CEPII Gravity"),
    "log_gdp_per_capita": ("GDP per capita (log)", "CEPII Gravity"),
    "log_population": ("Population (log)", "CEPII Gravity"),
    "wto_member": ("WTO member", "CEPII Gravity"),
    "eu_member": ("EU member", "CEPII Gravity"),
    "trade_agreement": ("Trade agreement in force (or both in the EU)", "CEPII Gravity"),
    "both_wto": ("Both countries in the WTO", "CEPII Gravity"),
    "contiguous": ("Shared border", "CEPII Gravity"),
    "log_distance": ("Distance between population centres (log)", "CEPII Gravity"),
    "common_language": ("Common official language", "CEPII Gravity"),
    "colonial_tie": ("Colonial tie", "CEPII Gravity"),
    "uncertainty": ("World Uncertainty Index", "WUI"),
    "uncertainty_change_3y": ("Change in uncertainty over 3 years", "WUI"),
    "trade_uncertainty": ("World Trade Uncertainty Index", "WUI"),
    "trade_uncertainty_change_3y": ("Change in trade uncertainty over 3 years", "WUI"),
    "sanction_active": ("Sanction in force (sender -> target)", "Global Sanctions Data Base"),
    "trade_sanction_active": ("Trade sanction in force (sender -> target)", "Global Sanctions Data Base"),
    "import_restriction": ("Sender restricts imports from the target", "Global Sanctions Data Base"),
    "export_restriction": ("Sender restricts exports to the target", "Global Sanctions Data Base"),
    "complete_import_ban": ("Sender bans all imports from the target", "Global Sanctions Data Base"),
    "complete_export_ban": ("Sender bans all exports to the target", "Global Sanctions Data Base"),
    "partial_import_restriction": ("Sender restricts some imports from the target", "Global Sanctions Data Base"),
    "partial_export_restriction": ("Sender restricts some exports to the target", "Global Sanctions Data Base"),
    "complete_import_ban_years": ("Years a complete import ban has been in force", "Global Sanctions Data Base"),
    "complete_export_ban_years": ("Years a complete export ban has been in force", "Global Sanctions Data Base"),
    "complete_import_bans_faced": ("Countries banning all imports from it (log)", "Global Sanctions Data Base"),
    "financial_sanction_active": ("Financial sanction in force (sender -> target)", "Global Sanctions Data Base"),
    "payment_restriction": ("Payment-system restriction, e.g. SWIFT (sender -> target)", "GSDB Financial Sanctions"),
    "sanctions_faced": ("Countries sanctioning it (log)", "Global Sanctions Data Base"),
    "trade_sanctions_faced": ("Countries with trade sanctions on it (log)", "Global Sanctions Data Base"),
    "import_restrictions_faced": ("Countries restricting imports from it (log)", "Global Sanctions Data Base"),
    "financial_sanctions_faced": ("Countries with financial sanctions on it (log)", "Global Sanctions Data Base"),
    "payment_restrictions_faced": ("Countries restricting its payments (log)", "GSDB Financial Sanctions"),
    "sanctioning_countries": ("Countries sanctioning it (log)", "Global Sanctions Data Base"),
    "sanctions_imposed": ("Countries it sanctions (log)", "Global Sanctions Data Base"),
}


def describe_external_signals(signals: Optional[ExternalSignals]) -> pd.DataFrame:
    """Which signals are loaded, their source, and how much of the panel they cover (share of non-missing values).

    Pair coverage ignores the diagonal (a country paired with itself), which is always empty.
    """
    columns = ["signal", "label", "source", "level", "coverage"]
    if signals is None:
        return pd.DataFrame(columns=columns)
    off_diagonal = ~np.eye(len(signals.country_codes), dtype=bool)

    def row(name: str, level: str, covered: np.ndarray) -> dict:
        label, source = SIGNAL_DESCRIPTIONS.get(name, (name, "-"))
        return {"signal": name, "label": label, "source": source, "level": level, "coverage": float(np.mean(covered))}

    rows = [row(name, "country", ~np.isnan(values)) for name, values in signals.country_values.items()]
    rows += [row(name, "country pair", ~np.isnan(values)[:, off_diagonal]) for name, values in signals.pair_values.items()]
    return pd.DataFrame(rows, columns=columns)


# ----- Which country of each source is which Atlas country -----

NOT_A_STATE = "not a state (e.g. terrorist organisations or a group of targets)"
HISTORICAL_STATE = "historical state, nothing after 1994 (e.g. Yugoslavia, the USSR)"
SUCCEEDED_STATE = "ended after 1994; the Atlas data use its successors (e.g. Serbia and Montenegro -> SRB, MNE)"
NOT_IN_ATLAS = "not a separate country in the Atlas data (e.g. Monaco or Reunion counted with France, Puerto Rico with the US)"


def _unmatched_reason(code: str, last_year: Optional[int], first_panel_year: int) -> str:
    if code.strip() == "":
        return NOT_A_STATE
    if last_year is None:
        return NOT_IN_ATLAS
    return HISTORICAL_STATE if last_year < first_panel_year else SUCCEEDED_STATE


def country_mapping_tables(
    signals: ExternalSignals,
    country_metadata: pd.DataFrame,
    external_directory: Path,
    section1_codes: Sequence[str],
    section2_codes: Sequence[str],
    atlas_codes: Sequence[str] = (),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(what each external source holds for every Atlas country, the codes of each source that match no Atlas country).

    Every source uses ISO3 codes like the Atlas data, so countries are matched by code; these tables show where that
    leaves gaps. Per Atlas country: CEPII (listed, years with GDP, share of partners with a distance), GSDB (sanction
    cases against it and by it since 1995, years in which some country banned all imports from it), WUI (years covered).
    Not matched: per source and code, the number of records and years, and why it has no Atlas country; with
    `atlas_codes` (every code of the Atlas country-pair data) also the Atlas codes the project cannot use.
    """
    codes = [str(code) for code in signals.country_codes]
    names = country_metadata.set_index("country_code")["country_name"].to_dict()
    files = find_external_files(external_directory)
    years = signals.years
    view = signals.up_to(int(years[-1]))
    last_cepii_year = 2021  # CEPII Gravity V202211 ends in 2021; later years are carried forward

    per_country = pd.DataFrame({
        "country_code": codes,
        "country_name": [names.get(code, "") for code in codes],
        "in_section1": np.isin(codes, list(section1_codes)),
        "in_section2": np.isin(codes, list(section2_codes)),
    })
    cepii_list = None
    if "cepii_gravity" in files:
        country_files = sorted(files["cepii_gravity"].parent.glob("Countries_V*.csv"))
        if country_files:
            cepii_list = pd.read_csv(country_files[-1], dtype=str, keep_default_na=False)
            per_country["cepii_listed"] = per_country["country_code"].isin(set(cepii_list["iso3"]))
        gdp = signals.country_values.get("log_gdp")
        if gdp is not None:
            per_country["cepii_years_with_gdp"] = (~np.isnan(gdp[years <= last_cepii_year])).sum(axis=0)
        distance = signals.pair_values.get("log_distance")
        if distance is not None:
            has_distance = ~np.isnan(distance).all(axis=0)
            per_country["cepii_partners_with_distance"] = (has_distance.sum(axis=1) / max(len(codes) - 1, 1)).round(3)
    if "world_uncertainty_index" in files and "uncertainty" in signals.country_values:
        per_country["wui_years"] = (~np.isnan(signals.country_values["uncertainty"])).sum(axis=0)

    not_matched = []
    gsdb_files = [files[key] for key in ("global_sanctions_database", "gsdb_financial_sanctions") if key in files]
    if gsdb_files:
        release = pd.read_stata(gsdb_files[0])
        release_year = _year_numbers(release)
        recent = release[release_year >= years[0]]
        per_country["gsdb_cases_against_it"] = per_country["country_code"].map(
            recent.groupby("sanctioned_state_iso3")["case_id"].nunique()).fillna(0).astype(int)
        per_country["gsdb_cases_it_imposes"] = per_country["country_code"].map(
            recent.groupby("sanctioning_state_iso3")["case_id"].nunique()).fillna(0).astype(int)
        if view.has("complete_import_ban"):
            per_country["years_some_country_bans_all_its_exports"] = (signals.pair_values["complete_import_ban"].sum(axis=1) > 0).sum(axis=0)
        for source_name, file_path in zip(("GSDB release 5", "GSDB financial sanctions"), gsdb_files):
            table = release if file_path == gsdb_files[0] else pd.read_stata(file_path)
            table_year = _year_numbers(table)
            for role in ("sanctioning", "sanctioned"):
                code_column, name_column = f"{role}_state_iso3", f"{role}_state"
                unmatched = ~table[code_column].astype(str).isin(codes)
                grouped = table[unmatched].assign(year_number=table_year[unmatched]).groupby(code_column)
                for code, rows in grouped:
                    last_year = int(rows["year_number"].max())
                    reason = (NOT_A_STATE if str(code).strip() == "" else
                              HISTORICAL_STATE if last_year < int(years[0]) else NOT_IN_ATLAS)
                    example_names = rows[name_column].astype(str).drop_duplicates().head(2).tolist() if name_column in rows else []
                    not_matched.append({
                        "source": source_name, "role": "sender" if role == "sanctioning" else "target", "code": str(code),
                        "name": "; ".join(example_names), "records": len(rows),
                        "records_since_1995": int((rows["year_number"] >= years[0]).sum()),
                        "first_year": int(rows["year_number"].min()), "last_year": last_year, "reason": reason,
                    })
    if cepii_list is not None:
        for row in cepii_list[~cepii_list["iso3"].isin(codes)].itertuples(index=False):
            last_year = int(row.last_year) if str(row.last_year).strip().isdigit() else None
            not_matched.append({
                "source": "CEPII Gravity", "role": "country", "code": row.iso3, "name": row.country, "records": np.nan,
                "records_since_1995": np.nan, "first_year": int(row.first_year) if str(row.first_year).strip().isdigit() else np.nan,
                "last_year": last_year if last_year is not None else np.nan,
                "reason": _unmatched_reason(str(row.iso3), last_year, int(years[0])),
            })
    if "world_uncertainty_index" in files:
        workbook = pd.read_excel(files["world_uncertainty_index"], sheet_name=None, header=None)
        sheet = next((workbook[name] for name in UNCERTAINTY_SHEETS["uncertainty"] if name in workbook), None)
        table = _quarterly_country_table(sheet) if sheet is not None else None
        if table is not None:
            for code in sorted(set(table.columns) - set(codes)):
                not_matched.append({"source": "World Uncertainty Index", "role": "country", "code": code,
                                    "name": names.get(code, ""), "records": int(table[code].notna().sum()),
                                    "records_since_1995": int(table.loc[table.index >= years[0], code].notna().sum()),
                                    "first_year": np.nan, "last_year": np.nan, "reason": NOT_IN_ATLAS})
    for code in sorted(set(atlas_codes) - set(codes)):
        not_matched.append({"source": "Atlas trade data", "role": "country", "code": code, "name": names.get(code, ""),
                            "records": np.nan, "records_since_1995": np.nan, "first_year": np.nan, "last_year": np.nan,
                            "reason": "not in the reference country data (centroid, region), so left out of both sections"})
    not_matched_table = pd.DataFrame(not_matched, columns=[
        "source", "role", "code", "name", "records", "records_since_1995", "first_year", "last_year", "reason"])
    return per_country, not_matched_table.sort_values(["source", "records_since_1995"], ascending=[True, False], ignore_index=True)


def available_external_files(external_directory: Path) -> Sequence[str]:
    return sorted(path.name for path in external_directory.glob("*")) if external_directory.exists() else []
