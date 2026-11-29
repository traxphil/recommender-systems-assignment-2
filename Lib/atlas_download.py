"""Download Atlas files from Harvard Dataverse into Data/raw/.

Run from the repository folder (PowerShell):
    ..\\_env_recommender_systems\\Scripts\\python.exe -m Lib.atlas_download
        downloads the two default files (4-digit trade + product names)
    ..\\_env_recommender_systems\\Scripts\\python.exe -m Lib.atlas_download --list
        lists every file in the dataset with its size, without downloading
    ..\\_env_recommender_systems\\Scripts\\python.exe -m Lib.atlas_download hs92_country_product_year_6 "*country_country_product_year_6*"
        downloads every file whose name matches one of the patterns (* = any text)

Uses the public Dataverse API and downloads each file in its originally uploaded format
(CSV or Parquet rather than Dataverse's .tab copy).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from tqdm import tqdm

DATAVERSE_SERVER = "https://dataverse.harvard.edu"
ATLAS_HS92_DATASET_DOI = "doi:10.7910/DVN/T4CHWJ"  # Atlas of Economic Complexity: International Trade Data (HS, 92)
DEFAULT_FILE_PATTERNS = ("hs92_country_product_year_4", "product_hs92")
REQUEST_HEADERS = {"User-Agent": "cse258-assignment2-atlas-download"}
DEFAULT_DESTINATION_DIRECTORY = Path(__file__).resolve().parent.parent / "Data" / "raw"
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
CONFIRMATION_THRESHOLD_BYTES = 2 * 1024**3  # ask before downloading more than 2 GB


def list_dataset_files(dataset_doi: str) -> list[dict]:
    """Metadata of every file in the latest published version of the dataset."""
    listing_url = (
        f"{DATAVERSE_SERVER}/api/datasets/:persistentId/versions/:latest-published/files"
        f"?persistentId={dataset_doi}"
    )
    request = urllib.request.Request(listing_url, headers=REQUEST_HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.load(response)
    return [file_entry["dataFile"] for file_entry in payload["data"]]


def original_file_name(data_file: dict) -> str:
    """Dataverse converts ingested tables to .tab; originalFileName keeps the uploaded name (e.g. .csv)."""
    return data_file.get("originalFileName") or data_file["filename"]


def file_size_bytes(data_file: dict) -> int:
    """Size of the original upload if known, otherwise of the stored copy."""
    return int(data_file.get("originalFileSize") or data_file.get("filesize") or 0)


def matches_any_pattern(data_file: dict, file_patterns: list[str]) -> bool:
    """A pattern matches the full file name or the name without extension ("*" = any text)."""
    file_name = original_file_name(data_file)
    file_stem = Path(file_name).stem
    return any(
        fnmatch.fnmatch(file_name, pattern) or fnmatch.fnmatch(file_stem, pattern) for pattern in file_patterns
    )


def select_files(data_files: list[dict], file_patterns: list[str]) -> list[dict]:
    """All files matching a pattern; when one name exists in several formats, keep the CSV."""
    selected_by_stem: dict[str, dict] = {}
    for data_file in sorted(data_files, key=lambda candidate: Path(original_file_name(candidate)).suffix.lower() != ".csv"):
        file_stem = Path(original_file_name(data_file)).stem
        if matches_any_pattern(data_file, file_patterns) and file_stem not in selected_by_stem:
            selected_by_stem[file_stem] = data_file
    return sorted(selected_by_stem.values(), key=original_file_name)


def print_file_table(data_files: list[dict]) -> None:
    for data_file in sorted(data_files, key=original_file_name):
        print(f"{file_size_bytes(data_file) / 1024**2:>10.1f} MB  {original_file_name(data_file)}")
    print(f"{sum(file_size_bytes(data_file) for data_file in data_files) / 1024**3:>10.2f} GB  total")


def download_data_file(data_file: dict, destination_path: Path) -> None:
    """Stream one file to disk with a progress bar; a .part file avoids leaving half-written downloads."""
    download_url = f"{DATAVERSE_SERVER}/api/access/datafile/{data_file['id']}"
    if data_file.get("originalFileFormat"):
        download_url += "?format=original"

    partial_path = destination_path.with_name(destination_path.name + ".part")
    request = urllib.request.Request(download_url, headers=REQUEST_HEADERS)
    with urllib.request.urlopen(request, timeout=120) as response, open(partial_path, "wb") as output_file:
        total_bytes = int(response.headers.get("Content-Length") or 0) or None
        with tqdm(total=total_bytes, unit="B", unit_scale=True, desc=destination_path.name) as progress_bar:
            while chunk := response.read(DOWNLOAD_CHUNK_BYTES):
                output_file.write(chunk)
                progress_bar.update(len(chunk))
    partial_path.replace(destination_path)


def download_atlas_files(
    file_patterns: list[str],
    destination_directory: Path = DEFAULT_DESTINATION_DIRECTORY,
    dataset_doi: str = ATLAS_HS92_DATASET_DOI,
    skip_confirmation: bool = False,
) -> list[Path]:
    """Download every file matching the patterns; files that already exist are skipped."""
    data_files = list_dataset_files(dataset_doi)
    selected_files = select_files(data_files, file_patterns)
    if not selected_files:
        print(f"No file in {dataset_doi} matches {file_patterns}. Available files:")
        print_file_table(data_files)
        return []

    print("Selected files:")
    print_file_table(selected_files)
    total_bytes = sum(file_size_bytes(data_file) for data_file in selected_files)
    if total_bytes > CONFIRMATION_THRESHOLD_BYTES and not skip_confirmation:
        answer = input(f"Download {total_bytes / 1024**3:.1f} GB into {destination_directory}? [y/N] ")
        if answer.strip().lower() != "y":
            print("Cancelled.")
            return []

    destination_directory.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    for data_file in selected_files:
        destination_path = destination_directory / original_file_name(data_file)
        if destination_path.exists():
            print(f"Already downloaded: {destination_path}")
        else:
            download_data_file(data_file, destination_path)
        saved_paths.append(destination_path)
    return saved_paths


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Atlas of Economic Complexity files from Harvard Dataverse.")
    parser.add_argument("file_patterns", nargs="*", default=list(DEFAULT_FILE_PATTERNS),
                        help="file names or patterns with * (default: the 4-digit trade file and product names)")
    parser.add_argument("--list", action="store_true", help="only list the dataset's files and sizes")
    parser.add_argument("--dataset-doi", default=ATLAS_HS92_DATASET_DOI, help="another Atlas dataset, e.g. doi:10.7910/DVN/XXXXXX")
    parser.add_argument("--yes", action="store_true", help="do not ask before large downloads")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()
    try:
        if arguments.list:
            print_file_table(list_dataset_files(arguments.dataset_doi))
        else:
            for saved_path in download_atlas_files(
                arguments.file_patterns, dataset_doi=arguments.dataset_doi, skip_confirmation=arguments.yes
            ):
                print(f"Saved {saved_path}")
    except urllib.error.HTTPError as http_error:
        sys.exit(
            f"Dataverse refused the request ({http_error.code} {http_error.reason}). "
            "Download the files manually instead (see README.md)."
        )
