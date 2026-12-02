# Predicting Market Diversification & Trade Network Evolution

CSE 158/258 Assignment 2: export diversification and new trade partners as recommender problems.

- **Section 1, new exports.** Countries are the users, products (HS 1992, 4 digits, ~1,240) are the items, and
  "exports the product competitively" (revealed comparative advantage, RCA ≥ 1) is the implicit feedback. All ~209
  countries that report exports in every year take part (`task1_country_scope = "all"`).
- **Section 2, new trade links.** For five products (crude oil, LNG, wheat, potash fertiliser, integrated circuits),
  exporters are the users, importers are the items (~230 countries and territories), and a trade link is the implicit
  feedback: a flow of at least 2% of the importer's imports or of the exporter's exports of the product that year, and
  at least $1m (`link_definition = "either_share"`, `link_share = 0.02`).

The report (`assignment.ipynb`, exported as `workbook.html`) tells the story in three chapters:

1. **Three-year forecasts.** One model, trained on data up to 2014 and never updated, forecasts 2017-2019.
2. **Walk-forward forecasting.** The model is retrained every year and forecasts 2020-2024, through the pandemic and
   the war in Ukraine.
3. **What drives the forecasts, and where they fail.**

`model-documentation.ipynb` lists every model with its formula, where it is used and implemented, and its source.

## What is predicted, and how

- **Candidate** at forecast year *t*: RCA < 0.5 (Section 2: no link) in each of *t-2*, *t-1* and *t*.
- **Positive** at check year *t+3*: RCA ≥ 2 in both *t+2* and *t+3* and at least $1m of exports (Section 2: a link in
  both years). The two-year rule filters out one-off spikes.
- **Timeline (leak-free, by check year):** train 2000-2010, validate 2013-2014 (every setting and the ensemble weights
  are chosen here), then refit on everything known in 2014 (check years up to 2012 are complete by then). Chapter 1 checks the forecasts made in 2014-2016 (2017-2019)
  with the model frozen. Chapter 2 retrains every year (`refit`; `adaptive` and `frozen` are recorded too) and checks
  2020-2024.
- **Models:** simple signals (product-space density, similar countries, trading partners, Sapling Similarity, Eco
  Space density, gravity, link-prediction heuristics, ...), BPR latent factors, a logistic combiner, gradient-boosted
  trees with and without external data, export-basket trees per product (Section 1), trees pooled across 30 products
  (Section 2) and a sequence transformer. The final model is a rank ensemble of the learned models.
- **Ensemble weights:** Section 1 searches them on the validation years and pulls them halfway towards equal weights
  (`ensemble_weight_shrinkage`). Section 2 mixes one search over all five products with each product's own search
  (`task3_ensemble_pooling_strength`) and rewards agreement between members (`task3_ensemble_agreement_weight`).
  `rank_ensemble_previous_rule` keeps the earlier rule (plain search) for comparison.
- **Decisions (recall first):** scores are calibrated into probabilities on the validation years (isotonic regression,
  or Platt scaling below 300 validation positives) and shifted to the share of new events that stage 1 expects for the
  check year. Each section then names a multiple of the expected number of new events: `SECTION1_PREDICTION_BUDGET_SHARE`
  (3, split over countries by their candidates × smoothed past success rate) and `SECTION2_PREDICTION_BUDGET_SHARE`
  (2, per product and year), both at the top of `main.py`. Budgets of 1×, 2× and 3× and the earlier thresholds are
  recorded for comparison. The sizes were set after a first run compared these budgets (see the report).
- **External signals (optional):** CEPII Gravity (trade agreements, WTO, distance, language, colonial ties), the
  Global Sanctions Data Base (complete bans vs partial restrictions, financial sanctions) and the World Uncertainty
  Index feed a second boosted-tree model (`models_news/`). A forecast made in year *t* only sees external data up to *t*.
  The country mapping and every unmatched code are saved to `Data/results/`.

## Setup

1. Download the trade data from the Atlas of Economic Complexity Dataverse,
   *International Trade Data (HS, 92)*, doi:[10.7910/DVN/T4CHWJ](https://doi.org/10.7910/DVN/T4CHWJ),
   into `Data/raw/` with the download helper (run from the repository folder):
   ```
   ..\_env_recommender_systems\Scripts\python.exe -m Lib.atlas_download --list
   ..\_env_recommender_systems\Scripts\python.exe -m Lib.atlas_download hs92_country_product_year_4 hs92_country_country_year
   ..\_env_recommender_systems\Scripts\python.exe -m Lib.atlas_download "hs92_country_country_product_year_6_*"
   ```
   Product names and country centroids / land borders are already in `Data/reference/` (see its README for sources
   and licences).
2. Optional external signals, into `Data/raw/external/` (each source is optional):
   - CEPII Gravity, [cepii.fr](https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=8): the CSV
     (`Gravity_V202211.csv` or newer), Etalab 2.0 licence.
   - World Uncertainty Index, [worlduncertaintyindex.com](https://worlduncertaintyindex.com/data/): `WUI_Data.xlsx`.
   - Global Sanctions Data Base, [globalsanctionsdatabase.com](https://www.globalsanctionsdatabase.com/): release 5
     (`GSDB-R5_Dyadic.dta`) and the financial sanctions (`GSDB-FS_Dyadic.dta`), anywhere under `Data/raw/external/`.
   They are aligned to the panel once and cached in `Data/processed/external_signals_v4.npz`.
3. Install the extra packages:
   ```
   ..\_env_recommender_systems\Scripts\python.exe -m pip install plotly nbconvert nbclient pyarrow openpyxl xlrd
   ```

## Running

| Step | Command (from the repository folder) | Time | Writes |
|---|---|---|---|
| Train everything | `..\_env_recommender_systems\Scripts\python.exe run_training.py` | ~35 min | `Data/results/`, `train-models.ipynb` with outputs |
| Build the report | `..\_env_recommender_systems\Scripts\python.exe run_report.py` | ~2 min | `assignment.ipynb` with outputs, `workbook.html`, `workbook.pdf` |

Both scripts can also be started with "Run Python File" in VS Code. They run the notebooks top to bottom in a fresh
kernel and log every finished cell to `Data/results/run_log.txt`. The PDF is printed from `workbook.html` by Microsoft
Edge (or Chrome) without a window, on A4 landscape pages; the maps need an internet connection for their outlines. The notebooks can still be run by hand (Restart, then
Run All). `main.py` alone runs the whole pipeline without a notebook. The first run builds the RCA panel and cuts the 30
Section 2 products out of the ~12 GB of bilateral files (both cached in `Data/processed/`).

## Structure

```
Data/
  raw/         Atlas downloads; external/ for CEPII Gravity, sanctions and uncertainty data (not in git)
  processed/   cached RCA panel, Section 2 product flows and external signals (not in git)
  reference/   product names, country centroids and land borders (with licences), the earlier Section 1 run's metrics
  results/     task1_new_exports/, task3_new_trade_links/, the external-data mapping and run_log.txt
docs/
  model_architecture.svg  the diagram in model-documentation.ipynb
Lib/
  shared_types.py         data containers and the model interface (fit / update / score)
  atlas_download.py       Dataverse download helper
  atlas_loading.py        Atlas files -> tidy tables, country selection, product and country metadata
  bilateral_extraction.py streams the bilateral 6-digit files and keeps selected product groups
  rca_panel.py            years x rows x columns panel with a look-ahead guard (up_to); Section 2 link panels
  candidates.py           candidate pairs and lasting-positive labels
  country_groups.py       MSCI World / rest of the world / earlier 125-country scope
  evaluation.py           AUC, average precision, decision rules and budgets, result and forecast tables
  calibration.py          probabilities from scores (isotonic / Platt) and decision thresholds
  level_adjustment.py     stage 1: expected share of new events per check year; past success rates per country
  torch_training.py       training loop with early stopping
  walk_forward.py         rolling-origin evaluation with update policies
  external_data.py        CEPII Gravity, sanctions and uncertainty data -> yearly country / pair arrays
  plotting.py             shared plotly theme, maps, bar charts, tables (styled_table)
  network_plots.py        product space, trade-network maps, supplier shares
  insights.py             numbers behind the report (trade totals, outcomes of every new export)
  report.py               everything the report shows: loading, numbers in the text, all charts
  notebook_runner.py      runs a notebook in a fresh kernel and logs progress (used by run_*.py)
models_trade/             models built on the trade data (signals, BPR, combiner, trees, transformer, ensemble)
models_news/              features and models built on the external data (gravity, sanctions, agreements)
main.py                   settings (ExperimentConfig, budget shares at the top) and the pipeline for both sections
train-models.ipynb        runs the pipeline step by step
assignment.ipynb          the report (one call into Lib/report.py per cell), exported to workbook.html and workbook.pdf
model-documentation.ipynb formulas, implementation paths and sources of every model (for reading only)
run_training.py           retrains everything (executes train-models.ipynb)
run_report.py             builds the report, workbook.html and workbook.pdf
```
