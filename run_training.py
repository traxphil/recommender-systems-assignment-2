"""Retrain every model: executes train-models.ipynb top to bottom and writes Data/results/.

Run from the repository root:  ..\\_env_recommender_systems\\Scripts\\python.exe run_training.py
(or open this file in VS Code and click "Run Python File"). Progress: Data/results/run_log.txt.
"""
from Lib.notebook_runner import execute_notebook, run_steps, use_project_python

if __name__ == "__main__":
    use_project_python(__file__)
    run_steps([("train models (train-models.ipynb)", lambda: execute_notebook("train-models.ipynb"))])
