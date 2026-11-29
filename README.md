# Who exports what next?

CSE 158/258 Assignment 2: export diversification and new trade links as recommender problems.

- **Task 1 — new exports.** Countries are the users, products (HS92 4-digit) are the items, and
  "exports the product competitively" (revealed comparative advantage, RCA >= 1) is the implicit feedback. Every
  country that reports exports in every year takes part (`task1_country_scope = "all"`; `"large_exporters"` = the
  earlier 125 countries with at least $1bn of exports a year). Results are also reported per country group: MSCI World
  (the 23 developed markets), the rest of the world, the earlier 125-country scope and all countries
  (`Lib/country_groups.py`, `metrics_by_country_group.csv`).
- **Task 3 — new trade links.** For a handful of products (crude oil, LNG, wheat, potash fertiliser, integrated circuits),
  exporters are the users, importers are the items (every country and territory in the data, ~230), and a trade link is the implicit feedback: a flow of at least 2% of the
  importer's imports or of the exporter's exports of the product that year (it matters to one side), and at least $1m
  (`link_definition = "either_share"`, `link_share = 0.02`; importer-only shares and per-product dollar floors are the
  alternatives). Labels, features, the pooled model and the stage-1 prior model all use this definition.

## Prediction target, timeline and decisions

- **Candidate** at origin year *t*: RCA < 0.5 (Task 3: flow below half of what a link needs) in each of *t-2*, *t-1* and *t*.
- **Positive** at check year *t+3*: RCA >= 2 in both *t+2* and *t+3* and at least $1m of exports
  (Task 3: a link in both years). The two-year rule filters out one-off spikes; the RCA bar of 2 keeps
  strong new exports (`ExperimentConfig.task1_success_rca_threshold`).
- **Timeline (3-year forecasts, leak-free, by check year):** train 2000-2010, validate 2013-2014, refit on 2000-2014;
  test forecasts made 2014-2016 and checked 2017-2019, the last of them is **forecast 1** (made 2016, checked 2019,
  before the pandemic); walk-forward from 2017 in which models may learn from each newly revealed year (`frozen`,
  `refit`, `adaptive`); **forecast 2** made in 2021 and checked in 2024 (`ExperimentConfig.headline_update_policy`);
  forecasts checked 2020-2023 in between.
- **Decisions:** every model's scores are calibrated into probabilities on the validation years (isotonic regression,
  or Platt scaling below 300 validation positives) and a candidate is a prediction when its probability reaches a
  threshold chosen on the validation years (`Lib/calibration.py`). No fixed top-k lists. Task 1: best F1.
  Task 3: per product and year, the most likely links, as many as the staged forecast expects to form
  (`task3_decision_mode = "budget"`, `task3_prediction_budget_share` = 1.0; 2.0 = twice as many). The alternative
  `"threshold"` is precision first: best F0.5 among thresholds backed by at least 10 validation predictions. The Task 3
  ensemble rewards agreement between its members (`task3_ensemble_agreement_weight`).
- **Staged forecast:** stage 1 forecasts each check year's share of candidates that come true from the shares known
  at the forecast date; the calibrated probabilities are shifted to it (prior-shift correction), so the number of
  predictions follows busy and quiet years. The rule (none, recent mean, damped trend) is chosen per section on check
  years before testing (`Lib/level_adjustment.py`, `task1_level_rule`, `task3_level_rule`).
- **Regularization:** chosen on the validation years like every other setting: L2 on BPR's embeddings, the logistic
  combiner's C, the transformer's dropout and weight decay, and a heavily regularized option in the tree grids;
  early stopping for every neural model and the trees.
- **Metrics:** precision, recall and F1 of the predictions; AUC and average precision of the ranking; everything next
  to what random guessing scores on the same candidates.
- **External signals (optional):** trade agreements, WTO membership, distance, language and colonial ties (CEPII
  Gravity), sanctions in force with the direction of trade sanctions and payment-system restrictions (Global Sanctions
  Data Base release 5 and its financial-sanctions extension) and economic uncertainty (World Uncertainty Index) feed a
  second boosted-tree model in `models_news/`, including a gravity-model "expected flow" for trade links. A forecast
  made in year *t* only sees external data up to *t*. Countries are matched by ISO3 code; the pipeline saves the
  mapping per Atlas country and every unmatched code with the reason (`external_country_mapping.csv`,
  `external_codes_not_matched.csv`). Sanctions are split into complete bans and partial restrictions (with how long a
  ban has lasted and when a restriction was lifted); a trade agreement counts with its years in force (Section 1: newly
  opened agreement markets weighted by exp(-(years in force - 1) / 3)).
- **Direction forcing:** the trees with external data (and the pooled link trees) try every setting with and without
  LightGBM monotone constraints for features whose direction is settled (a complete ban can only lower a score, a trade
  agreement only raise it, distance only lower it); the validation years decide (`external_direction_forcing`).
- **Pooled link model:** one set of boosted trees learns from new links in the five products plus 25 related ones
  (`pooled_training_product_groups`) and is used for each of the five (`models_trade/pooled_link_trees.py`).
- **Ideas from the export-forecasting literature (Task 1):** boosted trees per product on the whole export basket,
  with the forecast country left out of training (Albora et al. 2023; compact inputs as in Fessina et al. 2024;
  `models_trade/export_basket_trees.py`, four settings chosen on validation); Sapling Similarity collaborative
  filtering (Albora, Rossi Mori & Zaccaria 2023); a directed relatedness learned from past appearances (the Eco
  Space idea of O'Clery et al. 2021); Economic Fitness and Complexity (Tacchella et al. 2012) and past success rates
  per country and product as tree features (`use_literature_signals`, `use_export_basket_trees`).
- **Final model:** a rank ensemble of BPR, the logistic combiner, gradient-boosted trees (with and without the
  external signals; Task 1 also the export-basket trees, Task 3 the pooled trees) and a sequence transformer. A second
  ensemble without the external signals is kept for comparison.

## Setup

1. Download the trade data from the Atlas of Economic Complexity Dataverse,
   *International Trade Data (HS, 92)*, doi:[10.7910/DVN/T4CHWJ](https://doi.org/10.7910/DVN/T4CHWJ),
   into `Data/raw/` with the download helper (run from the repository folder):
   ```
   ..\_env_recommender_systems\Scripts\python.exe -m Lib.atlas_download --list
   ..\_env_recommender_systems\Scripts\python.exe -m Lib.atlas_download hs92_country_product_year_4 hs92_country_country_year
   ..\_env_recommender_systems\Scripts\python.exe -m Lib.atlas_download "hs92_country_country_product_year_6_*"
   ```
   `--list` shows every file with its size; any file name or pattern with `*` can be downloaded.
   Product names and country centroids / land borders are already in `Data/reference/` (see its README for sources and licences).
2. Optional external signals, into `Data/raw/external/` (each source is optional; the pipeline uses what it finds):
   - CEPII Gravity, [cepii.fr](https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=8): the CSV
     (`Gravity_V202211.csv` or newer, any `Gravity_V*.csv`), Etalab 2.0 licence.
   - World Uncertainty Index, [worlduncertaintyindex.com](https://worlduncertaintyindex.com/data/): `WUI_Data.xlsx`.
   - Global Sanctions Data Base, [globalsanctionsdatabase.com](https://www.globalsanctionsdatabase.com/): sent by
     e-mail after a request form. Unzip release 5 (`GSDB-R5_Dyadic.dta`) and the financial sanctions
     (`GSDB-FS_Dyadic.dta`) anywhere under `Data/raw/external/`; the dyadic (sender-target-year) files are used.
   They are aligned to the panel once and cached in `Data/processed/external_signals_v4.npz`; adding a new source
   file later rebuilds the cache automatically.
3. Install the extra packages (interactive figures, HTML export, Excel readers for the external data):
   ```
   ..\_env_recommender_systems\Scripts\python.exe -m pip install plotly nbconvert pyarrow openpyxl xlrd
   ```
4. Run the pipeline, either all at once or step by step in `train-models.ipynb`:
   ```
   ..\_env_recommender_systems\Scripts\python.exe main.py
   ```
   The first run builds the RCA panel and cuts the 30 Task 3 products (5 studied, 25 for the pooled model) out of
   the ~12 GB of bilateral files (both cached in `Data/processed/`). The export-basket trees train ~1,240 small
   models per fit in parallel on every CPU core (`basket_tree_worker_count`); with 8 cores they add roughly 15-30
   minutes including the yearly refits of the walk-forward.
5. Run `assignment.ipynb` (it only reads `Data/results/`), then export it without the code cells:
   ```
   ..\_env_recommender_systems\Scripts\jupyter.exe nbconvert --to html --no-input assignment.ipynb --output workbook.html
   ```

## Structure

```
Data/
  raw/         Atlas downloads; external/ for CEPII Gravity, sanctions and uncertainty data (not in git)
  processed/   cached RCA panel, Task 3 product flows and external signals (not in git)
  reference/   product names, country centroids and land borders (with licences), the earlier Section 1 run's metrics
  results/     task1_new_exports/, task3_new_trade_links/ and external_signal_coverage.csv (written by main.py)
Lib/
  shared_types.py         data containers and the model interface (fit / update / score)
  atlas_download.py       Dataverse download helper
  atlas_loading.py        Atlas files -> tidy tables, country selection, product and country metadata
  bilateral_extraction.py streams the bilateral 6-digit files and keeps selected product groups
  rca_panel.py            years x rows x columns panel with a look-ahead guard (up_to); Task 3 link panels
  candidates.py           candidate pairs and lasting-positive labels
  country_groups.py       MSCI World / rest of the world / earlier 125-country scope, for metrics per group
  evaluation.py           per-row AUC, average precision, precision@k, threshold metrics, result and forecast tables
  calibration.py          probabilities from scores (isotonic / Platt) and the F1-optimal decision threshold
  torch_training.py       training loop with early stopping
  walk_forward.py         rolling-origin evaluation with update policies
  plotting.py             shared plotly theme, metric charts, maps, high-contrast tables (styled_table)
  insights.py             numbers behind the notebook's narrative (trade totals, comebacks, hypothesis verdicts)
  network_plots.py        product space, trade-network maps and communities, predicted-vs-actual charts
  external_data.py        CEPII Gravity, sanctions (incl. financial) and uncertainty data -> yearly country / pair arrays
models_trade/             models built on the trade data
  baselines.py               almost-there and global-trend baselines
  product_space_density.py   item-based CF (Hidalgo et al. 2007 proximity, cosine, Jaccard)
  country_neighbors.py       user-based CF
  network_signals.py         trading partners, land neighbours, customer demand, existing trade relationship
  bpr_latent_factors.py      BPR latent factor model (PyTorch, early stopping)
  logistic_combiner.py       logistic regression over all signals, with a shared feature cache for the ablation
  history_features.py        engineered features: pair history, density change, SVD fit, row / column dynamics, geography
  gradient_boosting.py       LightGBM on the engineered features (tree settings chosen on validation)
  sequence_transformer.py    transformer over each pair's last 8 years + row / column embeddings (PyTorch)
  rank_ensemble.py           weighted rank average of the trainable models (weights chosen on validation, agreement term)
  export_basket_trees.py     Task 1: boosted trees per product on the export basket, forecast country left out (Albora et al. 2023)
  sapling_similarity.py      Task 1: Sapling Similarity collaborative filtering (Albora, Rossi Mori & Zaccaria 2023)
  appearance_density.py      Task 1: directed relatedness learned from past appearances (O'Clery et al. 2021)
  fitness_complexity.py      Task 1: Economic Fitness and product Complexity features (Tacchella et al. 2012)
  activation_rates.py        Task 1: past success rates of the country and the product (leak-free fixed effects)
  link_features.py           Task 3: link-prediction scores, supplier concentration, exporter momentum, product context
  pooled_link_trees.py       Task 3: boosted trees learned across 30 products, shared by the five studied products
models_news/              models and features built on external (news- and institution-based) data
  external_features.py       country context, market access via trade agreements, pair institutions, sanctions and
                             substitution pressure
  gravity_features.py        PPML gravity model per year -> the flow it expects between two countries in a product
  gradient_boosting_news.py  the boosted trees with the external features added
main.py              settings (ExperimentConfig) and pipeline functions for both tasks
train-models.ipynb   runs the pipeline step by step
assignment.ipynb     figures and results, exported to HTML
```
