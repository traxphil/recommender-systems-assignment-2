"""Cut the large 6-digit bilateral Atlas files down to a handful of product groups (Task 3).

The four files hs92_country_country_product_year_6_*.csv are about 12 GB together. They are read in
batches, only rows of the selected products are kept, and flows are summed per
(year, exporter, importer, product group). The result is a small CSV that the rest of the pipeline uses,
so the large files can be deleted afterwards.

Product groups are lists of HS92 code prefixes, e.g. {"lng": ["271111"], "wheat": ["1001"]}.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

BILATERAL_COLUMNS = {
    "year": "year",
    "country_iso3_code": "exporter_code",
    "partner_iso3_code": "importer_code",
    "product_hs92_code": "product_code",
    "export_value": "export_value",
}
ROWS_PER_BATCH = 5_000_000


def product_group_of_codes(product_codes: pd.Series, product_groups: Mapping[str, Sequence[str]]) -> pd.Series:
    """Name of the first group whose prefix matches each product code, or NaN if none does."""
    group_names = pd.Series(np.nan, index=product_codes.index, dtype=object)
    for group_name, code_prefixes in product_groups.items():
        matches_group = product_codes.str.startswith(tuple(code_prefixes), na=False) & group_names.isna()
        group_names[matches_group] = group_name
    return group_names


def extract_product_groups(
    bilateral_files: Sequence[Path],
    product_groups: Mapping[str, Sequence[str]],
    output_file: Path,
) -> pd.DataFrame:
    """Stream the bilateral files and keep only the selected product groups.

    Returns (and saves) a table with columns year, exporter_code, importer_code, product_group, export_value.
    """
    if not bilateral_files:
        raise FileNotFoundError("No bilateral files found; download them with Lib.atlas_download first.")

    group_totals = []
    for bilateral_file in bilateral_files:
        batch_reader = pd.read_csv(
            bilateral_file,
            usecols=list(BILATERAL_COLUMNS),
            dtype={"country_iso3_code": str, "partner_iso3_code": str, "product_hs92_code": str},
            chunksize=ROWS_PER_BATCH,
        )
        for batch in tqdm(batch_reader, desc=bilateral_file.name, unit="batch"):
            batch = batch.rename(columns=BILATERAL_COLUMNS)
            # Match each distinct product code once (a few thousand), then map: fast even with many product groups
            distinct_codes = pd.Series(batch["product_code"].dropna().unique())
            group_of_code = dict(zip(distinct_codes, product_group_of_codes(distinct_codes, product_groups)))
            batch["product_group"] = batch["product_code"].map(group_of_code)
            selected_rows = batch.loc[batch["product_group"].notna() & (batch["export_value"] > 0)]
            if len(selected_rows):
                group_totals.append(
                    selected_rows.groupby(["year", "exporter_code", "importer_code", "product_group"], as_index=False)[
                        "export_value"
                    ].sum()
                )

    selected_flows = (
        pd.concat(group_totals, ignore_index=True)
        .groupby(["year", "exporter_code", "importer_code", "product_group"], as_index=False)["export_value"]
        .sum()
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    selected_flows.to_csv(output_file, index=False)
    return selected_flows


def load_product_group_flows(file_path: Path) -> pd.DataFrame:
    return pd.read_csv(
        file_path,
        dtype={"exporter_code": str, "importer_code": str, "product_group": str},
        keep_default_na=False,
    )
