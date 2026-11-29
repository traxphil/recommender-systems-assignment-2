"""Read the Atlas files and reference tables, and select the countries used in the panels.

Expected files:
    Data/raw/hs92_country_product_year_4.csv          country x product x year exports and imports
    Data/raw/hs92_country_country_year.csv            country x partner x year total exports
    Data/raw/hs92_country_country_product_year_6_*.csv  bilateral 6-digit flows (Task 3, see bilateral_extraction)
        (all from the Atlas Dataverse, doi:10.7910/DVN/T4CHWJ)
    Data/reference/hs92_atlas_classification.csv      product names, sectors, natural-resource flag
    Data/reference/country_metadata.csv               country names, centroids, regions, land borders
If a future Atlas release renames columns, adjust the column maps below.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Atlas column name -> name used in this project
TRADE_COLUMNS = {
    "year": "year",
    "country_iso3_code": "country_code",
    "product_hs92_code": "product_code",
    "export_value": "export_value",
    "import_value": "import_value",
}
COUNTRY_PAIR_COLUMNS = {
    "year": "year",
    "country_iso3_code": "country_code",
    "partner_iso3_code": "partner_code",
    "export_value": "export_value",
}

# "ANS" = "Areas not specified" in the Atlas: not a country
NOT_A_COUNTRY_CODES = {"ANS"}


def load_country_product_year(file_path: Path, product_digits: int = 4) -> pd.DataFrame:
    """Tidy table: year, country_code (ISO3), product_code (HS92), export_value, import_value (USD)."""
    code_columns_as_text = {"country_iso3_code": str, "product_hs92_code": str}
    if file_path.suffix.lower() == ".parquet":
        raw_trade = pd.read_parquet(file_path, columns=list(TRADE_COLUMNS))
    else:
        raw_trade = pd.read_csv(file_path, usecols=list(TRADE_COLUMNS), dtype=code_columns_as_text)

    trade = raw_trade.rename(columns=TRADE_COLUMNS)

    # Drop rows that are not a real (country, product): unspecified codes and HS chapter 99 ("unclassified")
    is_real_product = trade["product_code"].str.fullmatch(rf"\d{{{product_digits}}}", na=False)
    is_unclassified_product = trade["product_code"].str.startswith("99", na=False)
    is_real_country = ~trade["country_code"].isin(NOT_A_COUNTRY_CODES)
    trade = trade.loc[is_real_product & ~is_unclassified_product & is_real_country]

    return pd.DataFrame(
        {
            "year": trade["year"].astype(int).to_numpy(),
            "country_code": trade["country_code"].to_numpy(dtype=str),
            "product_code": trade["product_code"].to_numpy(dtype=str),
            "export_value": trade["export_value"].fillna(0.0).astype(float).to_numpy(),
            "import_value": trade["import_value"].fillna(0.0).astype(float).to_numpy(),
        }
    )


def load_country_pair_trade(file_path: Path) -> pd.DataFrame:
    """Tidy table: year, country_code, partner_code, export_value (total exports from country to partner)."""
    raw_pairs = pd.read_csv(
        file_path,
        usecols=list(COUNTRY_PAIR_COLUMNS),
        dtype={"country_iso3_code": str, "partner_iso3_code": str},
    ).rename(columns=COUNTRY_PAIR_COLUMNS)
    is_real_pair = ~raw_pairs["country_code"].isin(NOT_A_COUNTRY_CODES) & ~raw_pairs["partner_code"].isin(
        NOT_A_COUNTRY_CODES
    )
    country_pairs = raw_pairs.loc[is_real_pair]
    return pd.DataFrame(
        {
            "year": country_pairs["year"].astype(int).to_numpy(),
            "country_code": country_pairs["country_code"].to_numpy(dtype=str),
            "partner_code": country_pairs["partner_code"].to_numpy(dtype=str),
            "export_value": country_pairs["export_value"].fillna(0.0).astype(float).to_numpy(),
        }
    )


def select_countries(
    trade: pd.DataFrame,
    first_year: int,
    last_year: int,
    last_selection_year: int,
    minimum_average_exports_usd: float,
) -> np.ndarray:
    """Keep countries that report exports in every panel year and are large enough to give stable RCA values.

    The size threshold only looks at years up to `last_selection_year` (before testing starts),
    so the country set is not chosen with knowledge of later export growth.
    """
    yearly_exports_by_country = (
        trade.groupby(["country_code", "year"])["export_value"]
        .sum()
        .unstack("year")
        .reindex(columns=range(first_year, last_year + 1))
        .fillna(0.0)
    )
    reports_every_year = (yearly_exports_by_country > 0).all(axis=1)
    average_exports_until_selection = yearly_exports_by_country.loc[:, first_year:last_selection_year].mean(axis=1)
    is_large_enough = average_exports_until_selection >= minimum_average_exports_usd

    selected_country_codes = yearly_exports_by_country.index[reports_every_year & is_large_enough]
    return np.array(sorted(selected_country_codes), dtype=str)


def load_product_metadata(file_path: Path, digit_level: int = 4) -> pd.DataFrame:
    """Return product_code, product_name, product_description, sector and is_natural_resource.

    Reads the Growth Lab HS92 classification (Data/reference/hs92_atlas_classification.csv, from
    github.com/cid-harvard/classifications), which has one row per section, 2-, 4- and 6-digit product.
    """
    classification = pd.read_csv(file_path, dtype=str)
    products = classification[classification["level"] == f"{digit_level}digit"]

    # Sector = top-level section, e.g. "Textiles", "Minerals", "Electronics"
    section_names = classification[classification["level"] == "section"].set_index("code")["name_short_en"]

    # The natural-resource flag is set on 4-digit products; 6-digit products inherit it from their 4-digit parent
    natural_resource_four_digit_codes = set(
        classification.loc[
            (classification["level"] == "4digit") & (classification["natural_resource"] == "1"), "code"
        ]
    )
    is_natural_resource = (products["natural_resource"] == "1") | products["code"].str[:4].isin(
        natural_resource_four_digit_codes
    )

    return pd.DataFrame(
        {
            "product_code": products["code"].to_numpy(dtype=str),
            "product_name": products["name_short_en"].to_numpy(dtype=str),
            "product_description": products["name_en"].to_numpy(dtype=str),
            "sector": products["top_parent_id"].map(section_names).fillna("Unknown").to_numpy(dtype=str),
            "is_natural_resource": is_natural_resource.to_numpy(),
        }
    )


def load_country_metadata(file_path: Path) -> pd.DataFrame:
    """country_code, country_name, latitude, longitude, region, subregion, land_borders (list of ISO3 codes)."""
    country_metadata = pd.read_csv(file_path, dtype={"country_code": str, "land_borders": str}, keep_default_na=False)
    country_metadata["latitude"] = pd.to_numeric(country_metadata["latitude"], errors="coerce")
    country_metadata["longitude"] = pd.to_numeric(country_metadata["longitude"], errors="coerce")
    country_metadata["land_borders"] = country_metadata["land_borders"].map(
        lambda border_codes: [code for code in border_codes.split(";") if code]
    )
    return country_metadata


def land_border_matrix(country_codes: np.ndarray, country_metadata: pd.DataFrame) -> np.ndarray:
    """Boolean countries x countries matrix: True where two panel countries share a land border."""
    position_by_code = {code: position for position, code in enumerate(country_codes)}
    borders = np.zeros((len(country_codes), len(country_codes)), dtype=bool)
    for code, border_codes in zip(country_metadata["country_code"], country_metadata["land_borders"]):
        if code not in position_by_code:
            continue
        for border_code in border_codes:
            if border_code in position_by_code:
                borders[position_by_code[code], position_by_code[border_code]] = True
    return borders | borders.T
