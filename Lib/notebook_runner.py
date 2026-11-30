"""Run the project notebooks from a script (no Jupyter UI needed) and log progress to Data/results/run_log.txt.

Used by run_training.py and run_report.py at the repository root. Each notebook is executed top to bottom in a fresh
kernel and saved in place with its outputs, the same as "Restart" + "Run All" + "Save" in VS Code or Jupyter.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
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


# Print layout for the PDF: landscape A4 pages like slides, each chart kept whole, every chapter on a new page
PRINT_STYLE = """
<style>
@page { size: A4 landscape; margin: 9mm 10mm; }
html, body { -webkit-print-color-adjust: exact; print-color-adjust: exact; background: white; }
@media print { body { zoom: 0.8; } }
.jp-OutputArea-child, .jp-RenderedHTMLCommon table, .plotly-graph-div { break-inside: avoid; page-break-inside: avoid; }
.jp-MarkdownOutput h1 { break-before: page; page-break-before: always; }
.jp-Cell:first-child .jp-MarkdownOutput h1 { break-before: auto; page-break-before: auto; }
h1, h2, h3 { break-after: avoid; page-break-after: avoid; }
.modebar-container { display: none !important; }
</style>
"""
BROWSER_CANDIDATES = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
)


def find_browser() -> str | None:
    """Microsoft Edge (part of Windows) or Google Chrome; both print a page to PDF without extra packages."""
    for name in ("msedge", "chrome", "google-chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return found
    return next((path for path in BROWSER_CANDIDATES if Path(path).exists()), None)


def export_pdf(html_name: str, pdf_name: str, wait_seconds: int = 45) -> None:
    """Print the exported HTML report to PDF with a headless Edge or Chrome (charts and maps as on screen).

    Charts are drawn in a 1,390-pixel-wide window and printed at 80%, so a chart and the text above it share one A4
    landscape page; the browser waits until the charts (and the map outlines, loaded from the plotly CDN) are drawn.
    """
    browser = find_browser()
    if browser is None:
        log(f"{pdf_name}: skipped, no Edge or Chrome found (print {html_name} to PDF from a browser instead)")
        return
    html = (REPOSITORY_DIRECTORY / html_name).read_text(encoding="utf-8")
    html = html.replace("</head>", PRINT_STYLE + "</head>", 1)
    pdf_path = REPOSITORY_DIRECTORY / pdf_name
    with tempfile.TemporaryDirectory() as temporary_directory:
        print_page = Path(temporary_directory) / "report_for_print.html"
        print_page.write_text(html, encoding="utf-8")
        for headless_flag in ("--headless=new", "--headless"):
            pdf_path.unlink(missing_ok=True)
            command = [
                browser, headless_flag, "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                f"--user-data-dir={Path(temporary_directory) / 'browser_profile'}",
                "--window-size=1390,900", f"--virtual-time-budget={wait_seconds * 1000}",
                "--run-all-compositor-stages-before-draw", "--no-pdf-header-footer", "--print-to-pdf-no-header",
                f"--print-to-pdf={pdf_path}", print_page.as_uri(),
            ]
            subprocess.run(command, capture_output=True, timeout=wait_seconds + 180)
            if pdf_path.exists() and pdf_path.stat().st_size > 0:
                log(f"{pdf_name}: written ({pdf_path.stat().st_size / 1e6:.1f} MB, {Path(browser).stem})")
                return
    log(f"{pdf_name}: the browser did not write a PDF (print {html_name} to PDF from a browser instead)")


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
