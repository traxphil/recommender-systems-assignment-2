"""Build the report from the saved results: executes assignment.ipynb, exports workbook.html (no code shown)
and prints it to workbook.pdf (A4 landscape, with Edge or Chrome).

Run from the repository root:  ..\\_env_recommender_systems\\Scripts\\python.exe run_report.py
(or open this file in VS Code and click "Run Python File"). Progress: Data/results/run_log.txt.
"""
from Lib.notebook_runner import execute_notebook, export_html, export_pdf, run_steps, use_project_python

if __name__ == "__main__":
    use_project_python(__file__)
    run_steps([
        ("run the report (assignment.ipynb)", lambda: execute_notebook("assignment.ipynb")),
        ("export workbook.html", lambda: export_html("assignment.ipynb", "workbook.html")),
        ("print workbook.pdf", lambda: export_pdf("workbook.html", "workbook.pdf")),
    ])
