"""Run the project notebooks from a script (no Jupyter UI needed) and log progress to Data/results/run_log.txt.

Used by run_training.py and run_report.py at the repository root. Each notebook is executed top to bottom in a fresh
kernel and saved in place with its outputs, the same as "Restart" + "Run All" + "Save" in VS Code or Jupyter.
"""
from __future__ import annotations

import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
LOG_FILE = REPOSITORY_DIRECTORY / "Data" / "results" / "run_log.txt"
PROJECT_PYTHON = REPOSITORY_DIRECTORY.parent / "_env_recommender_systems" / "Scripts" / "python.exe"


def use_project_python(script_file: str) -> None:
    """Re-start the calling script with the project's virtual environment if another Python started it."""
    if PROJECT_PYTHON.exists() and Path(sys.executable).resolve() != PROJECT_PYTHON.resolve():
        sys.exit(subprocess.call([str(PROJECT_PYTHON), script_file, *sys.argv[1:]]))


def log(message: str) -> None:
    """Append one time-stamped line to the run log (and print it)."""
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {message}"
    print(line, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as log_file:
        log_file.write(line + "\n")


def execute_notebook(notebook_name: str) -> None:
    """Execute one notebook in place; every finished cell is logged with its duration."""
    import nbformat
    from nbclient import NotebookClient

    notebook_path = REPOSITORY_DIRECTORY / notebook_name
    notebook = nbformat.read(notebook_path, as_version=4)
    code_cell_count = sum(cell.cell_type == "code" for cell in notebook.cells)
    started = time.time()
    finished_cells = {"count": 0, "last": time.time()}

    def on_cell_executed(cell, cell_index, execute_reply) -> None:  # nbclient hook
        if cell.cell_type != "code":
            return
        finished_cells["count"] += 1
        now = time.time()
        log(f"{notebook_name}: cell {finished_cells['count']}/{code_cell_count} done ({now - finished_cells['last']:.0f} s)")
        finished_cells["last"] = now

    log(f"{notebook_name}: started")
    client = NotebookClient(
        notebook, timeout=None, kernel_name="python3", allow_errors=False,
        resources={"metadata": {"path": str(REPOSITORY_DIRECTORY)}}, on_cell_executed=on_cell_executed,
    )
    try:
        client.execute()
    finally:
        nbformat.write(notebook, notebook_path)  # keep the outputs, also those before a failing cell
    log(f"{notebook_name}: finished in {(time.time() - started) / 60:.1f} min")


def export_html(notebook_name: str, html_name: str) -> None:
    """Export a notebook to HTML without the code cells (what graders read)."""
    from nbconvert import HTMLExporter

    exporter = HTMLExporter(exclude_input=True, exclude_input_prompt=True, exclude_output_prompt=True)
    body, _ = exporter.from_filename(str(REPOSITORY_DIRECTORY / notebook_name))
    (REPOSITORY_DIRECTORY / html_name).write_text(body, encoding="utf-8")
    log(f"{html_name}: written")


def run_steps(steps: list[tuple[str, callable]]) -> None:
    """Run (label, function) steps in order; log FINISHED or FAILED with the traceback."""
    try:
        for label, step in steps:
            log(f"step: {label}")
            step()
        log("FINISHED")
    except Exception:  # noqa: BLE001 - the log is the only place the person sees the failure
        log("FAILED\n" + traceback.format_exc())
        raise
