"""Export-diversification recommender (CSE 158/258 Assignment 2).

Task 1: which products will a country start exporting competitively (and keep exporting)?
        countries = users, products = items, RCA >= 1 = implicit feedback   (unilateral Atlas data, HS92 4-digit)
        every country that reports exports in every year (config.task1_country_scope); results are also reported
        for MSCI World (developed markets), the rest of the world and the earlier scope (>= $1bn exports a year)
Task 3: for a handful of products, which exporter starts selling to which importer?
        exporters = users, importers = items, flow >= $1m = implicit feedback  (bilateral Atlas data, HS92 6-digit)

    python main.py          runs everything and writes Data/results/
    train-models.ipynb      runs the same functions step by step
    assignment.ipynb        only reads Data/results/ and makes the figures (exported to HTML)

Timeline (3-year forecasts):
    test         forecasts made in 2014-2016 by the validated models, checked in 2017-2019 (all before the pandemic);
                 headline forecast 1 = made in 2016, checked in 2019
    walk-forward 2017-2021: every year the models may learn from the outcomes revealed that year
    forecast 2   made in 2021 with everything known by then, checked in 2024
    in between   forecasts checked 2020-2023, for every update policy

Leak-free splits: a model that forecasts from origin year t is trained only on panel data up to t and on
outcomes that are known by t (label year <= t). With a 3-year horizon, validation outcomes must be known by the
first test origin (2014), so validation uses check years 2013-2014 (forecasts made in 2010-2011) and the
validation-stage models are trained on check years up to 2010 (the data start in 1995, the first forecast
needs three years of history, so the first check year is 2000).

External signals (models_news/, Lib/external_data.py): CEPII Gravity (trade agreements, WTO, distance, language,
colonial ties, GDP), the Global Sanctions Data Base and the World Uncertainty Index, read from Data/raw/external/.
They feed a second boosted-tree model; the final ensemble includes it, and a trade-only ensemble is kept next to it
to measure what the external data add. Every source is optional: without the files, the trade models run alone.

Decisions: every model's scores are calibrated into probabilities on the validation years (Lib/calibration.py) and
shifted to the share of new exports / links stage 1 expects (Lib/level_adjustment.py). Both sections then predict a
budget, recall first: SECTION1_PREDICTION_BUDGET_SHARE / SECTION2_PREDICTION_BUDGET_SHARE x the expected number.
Section 1 splits it over the countries by their expected new exports (each country's past success rate x its
candidates), Section 2 per product. The earlier thresholds (best F1; for links precision first) and budgets of 1x, 2x
and 3x are recorded for comparison.

Ensemble weights (models_trade/rank_ensemble.py): Section 1 searches them on its validation years and pulls them
halfway towards equal weights; Section 2 mixes a search over all five products' validation years with each product's
own search (partial pooling, BPR included). A second ensemble keeps the earlier rule for comparison.

Ideas from the export-forecasting literature (Task 1): boosted trees per product on the whole export basket,
trained with the forecast country left out (Albora et al. 2023; compact inputs as in Fessina et al. 2024), Sapling
Similarity collaborative filtering (Albora, Rossi Mori & Zaccaria 2023), a directed relatedness learned from past
appearances (the Eco Space idea of O'Clery et al. 2021), Fitness and Complexity (Tacchella et al. 2012) and past
success rates per country and product (the fixed effects of O'Clery et al.). The last four also feed the trees.

Trade links (Task 3): a link is a flow of at least 2% of the importer's imports or of the exporter's exports of the
product that year (it matters to at least one side), and at least $1m (config.link_definition, config.link_share; a
dollar floor per product is the alternative). Besides the per-product models, one set of boosted trees
learns from new links in ~30 products at once (models_trade/pooled_link_trees.py), and the ensemble rewards
agreement between its members (models_trade/rank_ensemble.py).
"""
from __future__ import annotations

# ===== How many predictions =====
# Each section predicts its share x as many new exports / trade links as stage 1 expects for the year: Section 1 split
# over the countries by the new exports each can be expected to add, Section 2 per product. The lists for 1x, 2x and 3x
# are recorded as well (ExperimentConfig.recorded_budget_shares). Change them here, or for one run:
# ExperimentConfig(task1_prediction_budget_share=..., task3_prediction_budget_share=...).
# Run of 29 Nov (check years 2017-2024): Section 1 precision stays ~2% from 1x to 3x, so 3x finds ~1.6x as many new
# exports as 1.6x at the same F1; Section 2 precision stays ~9-10% up to 2x and falls after it (F1 best at about 2x).
SECTION1_PREDICTION_BUDGET_SHARE = 3.0  # new exports
SECTION2_PREDICTION_BUDGET_SHARE = 2.0  # new trade links

import copy
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from Lib.atlas_loading import (
    land_border_matrix,
    load_country_metadata,
    load_country_pair_trade,
    load_country_product_year,
    select_countries,
)
from Lib.bilateral_extraction import extract_product_groups, load_product_group_flows
from Lib.calibration import DecisionRule, DecisionSettings
from Lib.candidates import ABSENCE_RCA_THRESHOLD, build_labeled_sets, describe_labeled_sets, earliest_origin_year
from Lib.country_groups import country_group_masks
from Lib.external_data import (
    ExternalSignals,
    build_external_signals,
    country_mapping_tables,
    describe_external_signals,
    find_external_files,
)
from Lib.level_adjustment import choose_level_rule, forecast_base_rate, row_success_rates, yearly_base_rates
from Lib.evaluation import forecast_table, random_guessing_reference, records_to_tables, summarize_ranking_metrics
from Lib.plotting import training_history_table
from Lib.rca_panel import RcaPanel, build_link_panel, build_rca_panel, link_thresholds, scatter_to_dense
from Lib.shared_types import UPDATE_POLICIES, ExportRecommender, ForecastRecord, LabeledCandidates, StatelessRecommender
from Lib.walk_forward import run_walk_forward
from models_trade import (
    AlmostThereBaseline,
    BprLatentFactorModel,
    CombinerFeatureTable,
    CountryNeighbors,
    CustomerDemandPull,
    DirectedAppearanceDensity,
    ExistingTradeRelationship,
    ExportBasketTrees,
    FeatureTable,
    FitnessComplexityFeatures,
    GeographicNeighbors,
    GlobalTrendBaseline,
    GradientBoostingRanker,
    LinkPredictionHeuristics,
    LogisticCombiner,
    PairGeography,
    PairHistoryFeatures,
    PastActivationRates,
    POOLED_MODEL_NAME,
    PooledLinkTrees,
    ProductContextFeatures,
    ProductSpaceDensity,
    RankEnsemble,
    RelatedProductLinks,
    RowColumnFeatures,
    SaplingCollaborativeFiltering,
    ScoreFeature,
    SequenceTransformerRanker,
    SupplierConcentration,
    TradePartnerNeighbors,
    choose_ensemble_weights,
)
from models_trade.gradient_boosting import DEFAULT_PARAMETER_GRID, SMALL_DATA_PARAMETER_GRID
from models_trade.rank_ensemble import choose_pooled_ensemble_weights, equal_weights, mix_weights
from models_news import (
    NEWS_MODEL_NAME,
    CountryContextFeatures,
    GravityExpectedFlow,
    GravityExpectedFlowSignal,
    GravityModel,
    MarketAccessFeatures,
    NewsGradientBoostingRanker,
    PairInstitutionFeatures,
    SanctionsAndSubstitution,
    TradeAgreementMarketAccess,
    trade_and_news_feature_table,
)

REPOSITORY_DIRECTORY = Path(__file__).resolve().parent
DATA_DIRECTORY = REPOSITORY_DIRECTORY / "Data"

TASK1_NAME = "task1_new_exports"
TASK3_NAME = "task3_new_trade_links"
FINAL_ENSEMBLE_NAME = "rank_ensemble"
TRADE_ENSEMBLE_NAME = "rank_ensemble_trade"  # built only when external signals are loaded
PREVIOUS_RULE_ENSEMBLE_NAME = "rank_ensemble_previous_rule"  # the earlier weighting rule, for comparison
BPR_FACTOR_COUNTS_TO_TRY = (16, 32, 64)

# Task 3 product groups: HS92 code prefixes (6-digit detail where it matters, e.g. LNG vs pipeline gas)
DEFAULT_PRODUCT_GROUPS = {
    "crude_oil": ("2709",),
    "lng": ("271111",),
    "wheat": ("1001",),
    "potash_fertilizer": ("3104",),
    "integrated_circuits": ("8542",),
}

# Extra products whose new trade links only train the pooled link model (models_trade/pooled_link_trees.py):
# related energy, food, fertiliser, metal, chemical and electronics products (HS92 code prefixes)
DEFAULT_POOLED_TRAINING_PRODUCT_GROUPS = {
    "pipeline_gas": ("271121",),
    "coal": ("2701",),
    "refined_petroleum": ("2710",),
    "iron_ore": ("2601",),
    "copper_ore": ("2603",),
    "refined_copper": ("7403",),
    "aluminium": ("7601",),
    "maize": ("1005",),
    "rice": ("1006",),
    "barley": ("1003",),
    "soybeans": ("1201",),
    "palm_oil": ("1511",),
    "sugar": ("1701",),
    "coffee": ("0901",),
    "poultry_meat": ("0207",),
    "nitrogen_fertilizer": ("3102",),
    "phosphate_fertilizer": ("3103",),
    "mixed_fertilizer": ("3105",),
    "ammonia": ("2814",),
    "ethylene_polymers": ("3901",),
    "semiconductor_devices": ("8541",),
    "computers": ("8471",),
    "telephone_equipment": ("8517",),
    "medicaments": ("3004",),
    "cars": ("8703",),
}

# Readable names for slides and figures
TASK1_DISPLAY_NAMES = {
    "almost_there": "Almost there (own recent RCA)",
    "global_trend": "Global trend",
    "density_proximity": "Product-space density",
    "density_cosine": "Density (cosine)",
    "density_jaccard": "Density (Jaccard)",
    "country_neighbors_k10": "Similar export baskets",
    "trade_partner_neighbors": "Trading partners",
    "geographic_neighbors": "Land neighbours",
    "customer_demand_pull": "Customer demand",
    "bpr_latent_factors": "BPR latent factors",
    "logistic_combiner": "Logistic combiner",
    "gradient_boosting": "Gradient-boosted trees",
    "sequence_transformer": "Sequence transformer",
    "gradient_boosting_news": "Boosted trees + external data",
    "trade_agreement_market_access": "Demand inside trade agreements",
    "rank_ensemble_trade": "Ensemble without external data",
    "rank_ensemble": "Ensemble (final model)",
    "rank_ensemble_previous_rule": "Ensemble, earlier weighting rule",
    "export_basket_trees": "Export-basket trees per product",
    "sapling_similarity": "Sapling Similarity CF",
    "appearance_density": "Directed appearance density",
    "country_log_fitness": "Country fitness",
    "product_log_complexity": "Product complexity",
    "complexity_minus_fitness": "Complexity minus fitness",
    "fitness_growth_three_years": "Fitness growth (3 years)",
    "country_past_success_rate": "Country's past success rate",
    "product_past_success_rate": "Product's past success rate",
    "sector profile (HS 2-digit)": "Sector profile (HS 2-digit)",
    "country size and diversity": "Country size and diversity",
    "related products": "Related products' RCA",
    "own recent RCA": "Own recent RCA",
    "country_uncertainty": "Country uncertainty (WUI)",
    "country_uncertainty_change_3y": "Change in uncertainty (3 years)",
    "country_trade_uncertainty": "Trade uncertainty (WTUI)",
    "country_log_gdp_per_capita": "GDP per capita",
    "country_log_population": "Population",
    "country_wto_member": "WTO member",
    "country_sanctions_faced": "Countries sanctioning it",
    "country_trade_sanctions_faced": "Trade sanctions on the country",
    "country_financial_sanctions_faced": "Financial sanctions on the country",
    "country_payment_restrictions_faced": "Payment restrictions on the country",
    "agreement_market_share": "Demand inside trade agreements",
    "new_agreement_market_share": "Demand in newly opened agreement markets",
    "complete_ban_market_share": "Demand in markets closed by a complete ban",
    "partial_restriction_market_share": "Demand in markets with partial restrictions",
    "sanctioning_market_share": "Demand in markets restricting its imports",
    "log_agreement_partners": "Trade-agreement partners",
    "rca_change_last_two_years": "RCA trend",
    "log_row_diversity": "Country diversity",
    "log_column_ubiquity": "Product ubiquity",
    "rca_now": "RCA now",
    "rca_one_year_ago": "RCA one year ago",
    "rca_two_years_ago": "RCA two years ago",
    "log_value_now": "Export value now",
    "log_value_change_two_years": "Export value growth",
    "past_peak_rca": "Past peak RCA (re-entry)",
    "years_since_competitive": "Years since last competitive",
    "density_now": "Density now",
    "density_change_three_years": "Density change (3 years)",
    "latent_factor_affinity": "Latent-factor fit (SVD)",
    "row_log_total": "Country export size",
    "row_growth_three_years": "Country export growth",
    "row_log_diversity": "Country diversity",
    "row_recent_additions": "Country's recent new exports",
    "column_log_total": "World market size",
    "column_growth_three_years": "World market growth",
    "column_log_ubiquity": "Product ubiquity",
    "column_recent_additions": "Product's recent new exporters",
}
TASK3_DISPLAY_NAMES = {
    "almost_there": "Small flow already exists",
    "global_trend": "Importer is adding suppliers",
    "density_proximity": "Similar importers buy from it",
    "country_neighbors_k10": "Similar exporters sell there",
    "existing_trade_relationship": "Existing overall trade",
    "related_product_links": "Trade in related products",
    "bpr_latent_factors": "BPR latent factors",
    "logistic_combiner": "Logistic combiner",
    "gradient_boosting": "Gradient-boosted trees",
    "sequence_transformer": "Sequence transformer",
    "gradient_boosting_news": "Boosted trees + external data",
    "pooled_link_trees": "Trees learned across 30 products",
    "gravity_expected_flow": "Gravity: expected flow",
    "rank_ensemble_trade": "Ensemble without external data",
    "rank_ensemble": "Ensemble (final model)",
    "rank_ensemble_previous_rule": "Ensemble, earlier weighting rule",
    "common_trade_partners": "Common trade partners",
    "adamic_adar_trade_partners": "Common partners (Adamic-Adar)",
    "product_resource_allocation": "Paths via similar exporters",
    "importer_supplier_concentration": "Importer's supplier concentration",
    "importer_top_supplier_share": "Importer's top-supplier share",
    "exporter_world_share": "Exporter's world market share",
    "exporter_world_share_change_three_years": "Exporter's market-share gain",
    "product_log_world_trade": "Product's world trade",
    "product_world_trade_growth_three_years": "Product's trade growth",
    "product_log_link_count": "Product's number of links",
    "product_log_link_floor": "Product's link floor",
    "product_link_share": "Link definition (share of imports)",
    "gravity_expected_strength": "Gravity: expected flow",
    "gravity_gap": "Gravity: expected minus actual flow",
    "overall_trade_beyond_gravity": "Overall trade beyond gravity",
    "complete_ban_on_link": "Complete ban blocks the link",
    "complete_ban_years_on_link": "Years the complete ban has lasted",
    "partial_restriction_on_link": "Partial restriction on the link",
    "years_since_restriction_lifted": "Years since a restriction was lifted",
    "pair_agreement_years_in_force": "Years the trade agreement has been in force",
    "importer_restricts_imports_from_exporter": "Importer restricts imports from it",
    "exporter_restricts_exports_to_importer": "Exporter restricts exports there",
    "financial_sanction_between": "Financial sanctions between them",
    "payment_restriction_between": "Payment restrictions between them",
    "exporter_financial_sanctions_faced": "Financial sanctions on the exporter",
    "exporter_payment_restrictions_faced": "Payment restrictions on the exporter",
    "importer_imports_from_sanctioned_suppliers": "Importer buys from suppliers it sanctions",
    "importer_new_sanction_exposure": "Importer newly sanctions its suppliers",
    "exporter_markets_newly_closed": "Exporter's markets newly closed",
    "pair_trade_agreement": "Trade agreement in force",
    "pair_both_wto": "Both in the WTO",
    "pair_common_language": "Common official language",
    "pair_colonial_tie": "Colonial tie",
    "pair_log_distance": "Distance (CEPII)",
    "exporter_log_gdp": "Exporter GDP",
    "importer_log_gdp": "Importer GDP",
    "exporter_uncertainty": "Exporter uncertainty (WUI)",
    "importer_uncertainty": "Importer uncertainty (WUI)",
    "exporter_sanctions_faced": "Sanctions on the exporter",
    "importer_sanctions_faced": "Sanctions on the importer",
    "importer_sanctions_exporter": "Importer sanctions the exporter",
    "exporter_sanctions_importer": "Exporter sanctions the importer",
    "rca_change_last_two_years": "Flow trend",
    "log_row_diversity": "Exporter's customer count",
    "log_column_ubiquity": "Importer's supplier count",
    "rca_now": "Flow now",
    "rca_one_year_ago": "Flow one year ago",
    "rca_two_years_ago": "Flow two years ago",
    "log_value_now": "Flow value now",
    "log_value_change_two_years": "Flow growth",
    "past_peak_rca": "Past peak flow (re-entry)",
    "years_since_competitive": "Years since last link",
    "density_now": "Similar importers buy from it",
    "density_change_three_years": "Change in similar importers",
    "latent_factor_affinity": "Latent-factor fit (SVD)",
    "row_log_total": "Exporter size in the product",
    "row_growth_three_years": "Exporter growth",
    "row_log_diversity": "Exporter's customer count",
    "row_recent_additions": "Exporter's recent new customers",
    "column_log_total": "Importer size in the product",
    "column_growth_three_years": "Importer growth",
    "column_log_ubiquity": "Importer's supplier count",
    "column_recent_additions": "Importer's recent new suppliers",
    "log_distance_km": "Distance",
    "shares_land_border": "Shared land border",
    "same_subregion": "Same subregion",
}


@dataclass(frozen=True)
class ExperimentConfig:
    raw_trade_file: Path = DATA_DIRECTORY / "raw" / "hs92_country_product_year_4.csv"
    country_pair_file: Path = DATA_DIRECTORY / "raw" / "hs92_country_country_year.csv"
    bilateral_file_pattern: str = "hs92_country_country_product_year_6_*.csv"
    raw_product_file: Path = DATA_DIRECTORY / "reference" / "hs92_atlas_classification.csv"
    country_metadata_file: Path = DATA_DIRECTORY / "reference" / "country_metadata.csv"
    # Section 1 countries: "all" = every country that reports exports in every panel year (~200, the default);
    # "large_exporters" = only those with >= minimum_average_country_exports_usd a year up to 2010 (125, the earlier
    # scope). Results are reported for both groups either way (Lib/country_groups.py), and for MSCI World vs the rest.
    task1_country_scope: str = "all"
    # v2: countries selected on years up to the first validation origin of the 3-year design (2010)
    processed_panel_file: Path = DATA_DIRECTORY / "processed" / "rca_panel_hs92_4digit_v2.npz"
    all_countries_panel_file: Path = DATA_DIRECTORY / "processed" / "rca_panel_hs92_4digit_all_countries_v1.npz"
    product_group_flows_file: Path = DATA_DIRECTORY / "processed" / "product_group_flows.csv"
    results_directory: Path = DATA_DIRECTORY / "results"
    # External signals (CEPII Gravity, Global Sanctions Data Base, World Uncertainty Index); each file is optional
    external_data_directory: Path = DATA_DIRECTORY / "raw" / "external"
    external_signals_file: Path = DATA_DIRECTORY / "processed" / "external_signals_v4.npz"  # v4: complete vs partial bans
    use_external_signals: bool = True
    # Direction forcing (LightGBM monotone constraints) for the trees that use external data (and the pooled link
    # trees): a complete ban can only lower a score, a trade agreement only raise it, etc. (see
    # models_news/external_features.py). "validate" = every tree setting is tried with and without, the validation
    # years decide (twice the tuning time of those trees); "always"; "never".
    external_direction_forcing: str = "validate"

    first_panel_year: int = 1995
    last_panel_year: int = 2024

    # Target: candidate at t (RCA < 0.5 in t-2..t) -> positive if RCA >= 2 in both t+2 and t+3 (Section 1).
    # A threshold of 2 keeps strong new exports; the two-year rule is what filters out one-off spikes
    # (with it, about a quarter of successes fall back below 0.5 within two years; without it, about 40%).
    horizon_years: int = 3
    persistence_years: int = 2
    task1_success_rca_threshold: float = 2.0

    # Splits by *label* (check) year, the year in which the outcome is known
    validation_label_years: tuple[int, ...] = (2013, 2014)
    test_label_years: tuple[int, ...] = (2017, 2018, 2019)
    last_walk_forward_label_year: int = 2024
    # The second headline forecast (made in 2021, checked in 2024) comes from the walk-forward under this policy
    headline_update_policy: str = "refit"
    # Forecast rows below this probability are not saved (positives and predictions always are)
    minimum_saved_probability: float = 0.01
    # Staged forecast (Lib/level_adjustment.py): stage 1 forecasts each check year's base rate from the rates known at
    # the forecast date and shifts the probabilities to it. "auto" = the rule that was most accurate on check years
    # before testing; or one of "none", "recent_mean", "damped_trend".
    task1_level_rule: str = "auto"
    task3_level_rule: str = "auto"
    first_level_evaluation_year: int = 2005  # stage-1 rules are compared on check years 2005 .. first test origin

    # Section 1 decisions: "budget" = SECTION1_PREDICTION_BUDGET_SHARE x the new exports stage 1 expects, split over the
    # countries by the new exports each can be expected to add (task1_budget_per_country; else the best overall);
    # "threshold" = the earlier rule (best F1 on the validation years), which is recorded either way
    task1_decision_mode: str = "budget"
    task1_prediction_budget_share: float = SECTION1_PREDICTION_BUDGET_SHARE
    task1_budget_per_country: bool = True
    recorded_budget_shares: tuple[float, ...] = (1.0, 2.0, 3.0)  # budgets also recorded for comparison (both sections)

    # Countries need >= $1bn average exports (Atlas country-profile rule); new exports need >= $1m
    minimum_average_country_exports_usd: float = 1e9
    minimum_new_export_value_usd: float = 1e6
    combiner_regularization_strength: float = 1.0  # kept for compatibility; the grid below is what is used
    # Regularization, chosen on the validation years (the setting with the best validation metric is kept):
    combiner_regularization_strengths: tuple[float, ...] = (0.01, 0.1, 1.0)  # C of the logistic regression (smaller = stronger)
    bpr_regularization_strengths: tuple[float, ...] = (1e-4, 1e-3, 1e-2)  # L2 on embeddings and biases
    transformer_regularization_grid: tuple[tuple[float, float], ...] = ((0.1, 1e-4), (0.3, 1e-2))  # (dropout, weight decay)
    top_k: int = 10

    # Ideas from the export-forecasting literature (Task 1, see the module docstring). The export-basket trees train
    # one small model per product and fold (~1,240 products x 3 folds), many in parallel; they take most of the extra
    # time (roughly 15-30 minutes with 8 CPU cores, including the yearly refits of the walk-forward).
    use_literature_signals: bool = True  # Sapling Similarity, appearance density, Fitness/Complexity, past success rates
    use_export_basket_trees: bool = True
    basket_tree_fold_count: int = 3
    basket_tree_related_product_count: int = 40
    basket_tree_round_count: int = 60
    basket_tree_worker_count: Optional[int] = None  # None = every CPU core

    # Model selection: Task 1 ranks products per country (top-10 lists), Task 3 ranks all links of a product
    # (one top-30 list), so each task selects models on the average precision that matches its list
    task1_selection_metric: str = "mean_row_average_precision"
    task3_selection_metric: str = "global_average_precision"
    ensemble_weight_step: float = 0.1
    # Section 1: the searched weights are pulled this share of the way towards equal weights (0 = as searched)
    ensemble_weight_shrinkage: float = 0.5
    # Section 2: each product keeps n / (n + k) of its own searched weights (n = its validation positives) and takes
    # the rest from one search over all products' validation years; k = this pooling strength
    task3_ensemble_pooling_strength: float = 100.0
    # Below this many validation positives a weight search overfits (e.g. LNG: ~55 positives), so the ensemble
    # averages the three supervised models with equal weights instead
    minimum_validation_positives_for_weight_search: int = 300

    # Task 3
    product_groups: dict = field(default_factory=lambda: dict(DEFAULT_PRODUCT_GROUPS))
    # What counts as a trade link. "either_share" (default): the flow is at least link_share of the importer's imports
    # or of the exporter's exports of the product that year, and at least link_floor_usd ($1m): the relationship
    # matters to at least one side, with the same meaning for a small island and for China, and in 1997 and 2024.
    # "importer_share": only the importer's side ("a real supplier for that importer"). "floor": a dollar floor per
    # product (the highest of link_floor_choices_usd that leaves minimum_validation_links_for_floor links).
    # Every Task 3 part uses this definition: labels, features, the pooled model and the stage-1 prior (level) model.
    link_definition: str = "either_share"
    link_share: float = 0.02
    link_share_choices: tuple[float, ...] = (0.01, 0.02, 0.05)  # reported for comparison
    link_floor_usd: float = 1e6
    link_floor_choices_usd: tuple[float, ...] = (1e6, 2e6, 5e6, 10e6)
    minimum_validation_links_for_floor: int = 50
    # Decisions for trade links: precision first. F0.5 among thresholds backed by at least
    # task3_minimum_validation_predictions validation predictions. An optional floor on the cautious validation
    # precision (Wilson lower bound) can be set with task3_minimum_precision: 1/3 left four of five products
    # without any prediction, because even the top-3 links per year are right only 10-30% of the time.
    task3_decision_beta: float = 0.5
    task3_minimum_validation_predictions: int = 10
    task3_minimum_precision: Optional[float] = None
    precision_confidence_z: float = 1.0
    # How many links to predict. "budget" (default): as many as stage 1 expects to form, times
    # task3_prediction_budget_share (2.0 = twice as many). "threshold": the precision-first threshold above.
    # Precision barely changes with the list size (8-12% for most sizes), so a larger budget mainly finds more links.
    task3_decision_mode: str = "budget"
    task3_prediction_budget_share: float = SECTION2_PREDICTION_BUDGET_SHARE
    # Ensemble score = (1 - a) x mean rank + a x lowest member rank: high only when all members agree
    task3_ensemble_agreement_weight: float = 0.5
    # Trade links between every country and territory in the country-pair data (~230), not only the Task 1 panel:
    # small importers and exporters make up 3-17% of the links (wheat: 17%) although little of the value
    use_all_countries_for_links: bool = True
    # One tree model learned across many products (the five above plus these)
    use_pooled_link_model: bool = True
    pooled_training_product_groups: dict = field(default_factory=lambda: dict(DEFAULT_POOLED_TRAINING_PRODUCT_GROUPS))
    pooled_negative_sample_rate: float = 0.05  # all countries: ~52,000 candidate pairs per product and year
    link_bpr_factor_count: int = 16
    top_k_overall_links: int = 30

    device: str = "auto"  # GPU if PyTorch sees one

    @property
    def task1_panel_file(self) -> Path:
        if self.task1_country_scope == "all":
            return self.all_countries_panel_file
        if self.task1_country_scope == "large_exporters":
            return self.processed_panel_file
        raise ValueError(f"Unknown task1_country_scope {self.task1_country_scope!r} (use 'all' or 'large_exporters').")

    @property
    def first_validation_origin_year(self) -> int:
        return min(self.validation_label_years) - self.horizon_years

    @property
    def first_test_origin_year(self) -> int:
        return min(self.test_label_years) - self.horizon_years

    @property
    def first_walk_forward_label_year(self) -> int:
        """Test years are forecast by the validated model for every policy; learning affects later years only."""
        return max(self.test_label_years) + 1

    @property
    def first_learning_decision_year(self) -> int:
        return self.first_walk_forward_label_year - self.horizon_years

    def check_splits(self) -> None:
        """Validation outcomes must be known before the first test forecast is made."""
        if max(self.validation_label_years) > self.first_test_origin_year:
            raise ValueError(
                f"Validation label years must be <= {self.first_test_origin_year} (first test origin) "
                f"with a {self.horizon_years}-year horizon."
            )


@dataclass
class DatasetSplits:
    training_sets: list[LabeledCandidates]  # label year <= first validation origin
    validation_sets: list[LabeledCandidates]
    final_training_sets: list[LabeledCandidates]  # label year <= first test origin (includes validation years)
    test_sets: list[LabeledCandidates]  # only for describing the data; the walk-forward builds its own

    def describe(self) -> pd.DataFrame:
        training_label_years = {labeled_set.label_year for labeled_set in self.training_sets}
        validation_label_years = {labeled_set.label_year for labeled_set in self.validation_sets}
        refit_only_sets = [
            labeled_set for labeled_set in self.final_training_sets
            if labeled_set.label_year not in training_label_years | validation_label_years
        ]
        return pd.concat(
            [
                describe_labeled_sets(self.training_sets, "train"),
                describe_labeled_sets(refit_only_sets, "train (final refit only)"),
                describe_labeled_sets(self.validation_sets, "validation"),
                describe_labeled_sets(self.test_sets, "test"),
            ],
            ignore_index=True,
        ).sort_values("label_year", ignore_index=True)


@dataclass
class TaskResults:
    split_description: pd.DataFrame
    validation_metrics: pd.DataFrame
    combiner_ablation: pd.DataFrame
    metrics_by_year: pd.DataFrame
    metrics_by_row: pd.DataFrame
    forecasts: pd.DataFrame
    bpr_training_history: pd.DataFrame
    combiner_coefficients: pd.DataFrame
    gradient_boosting_importance: pd.DataFrame = field(default_factory=pd.DataFrame)
    transformer_training_history: pd.DataFrame = field(default_factory=pd.DataFrame)
    ensemble_weights: pd.DataFrame = field(default_factory=pd.DataFrame)
    decision_thresholds: pd.DataFrame = field(default_factory=pd.DataFrame)
    calibration: pd.DataFrame = field(default_factory=pd.DataFrame)
    link_floors: pd.DataFrame = field(default_factory=pd.DataFrame)  # Task 3: validation links per floor, chosen floor
    level_forecast: pd.DataFrame = field(default_factory=pd.DataFrame)  # stage 1: expected vs actual rate per check year
    level_rule_errors: pd.DataFrame = field(default_factory=pd.DataFrame)  # stage 1: rules compared before testing
    metrics_by_country_group: pd.DataFrame = field(default_factory=pd.DataFrame)  # Task 1: MSCI World vs rest, ...


RESULT_FILE_NAMES = {
    "split_description": "split_description.csv",
    "validation_metrics": "validation_metrics.csv",
    "combiner_ablation": "combiner_ablation.csv",
    "metrics_by_year": "metrics_by_year.csv",
    "metrics_by_row": "metrics_by_row.csv.gz",
    "forecasts": "forecasts.csv.gz",
    "bpr_training_history": "bpr_training_history.csv",
    "combiner_coefficients": "combiner_coefficients.csv",
    "gradient_boosting_importance": "gradient_boosting_importance.csv",
    "transformer_training_history": "transformer_training_history.csv",
    "ensemble_weights": "ensemble_weights.csv",
    "decision_thresholds": "decision_thresholds.csv",
    "calibration": "calibration.csv",
    "link_floors": "link_floors.csv",
    "level_forecast": "level_forecast.csv",
    "level_rule_errors": "level_rule_errors.csv",
    "metrics_by_country_group": "metrics_by_country_group.csv",
}


# ----- 1. Data -----


def load_or_build_panel(config: ExperimentConfig, rebuild: bool = False) -> RcaPanel:
    """Load the cached Task 1 panel, or build it from the raw Atlas files (pass rebuild=True after changing filters).

    config.task1_country_scope: "all" keeps every country that reports exports in every year, "large_exporters" only
    those averaging at least $1bn a year up to 2010. RCA is computed over all countries in both cases.
    """
    panel_file = config.task1_panel_file
    if panel_file.exists() and not rebuild:
        return RcaPanel.load(panel_file)
    for required_file in (config.raw_trade_file, config.country_pair_file):
        if not required_file.exists():
            raise FileNotFoundError(f"Download {required_file.name} to {required_file.parent} (see README.md).")

    trade = load_country_product_year(config.raw_trade_file)
    selected_country_codes = select_countries(
        trade,
        first_year=config.first_panel_year,
        last_year=config.last_panel_year,
        last_selection_year=config.first_validation_origin_year,
        minimum_average_exports_usd=(
            config.minimum_average_country_exports_usd if config.task1_country_scope == "large_exporters" else 0.0
        ),
    )
    panel = build_rca_panel(
        trade,
        selected_country_codes,
        config.first_panel_year,
        config.last_panel_year,
        country_pair_trade=load_country_pair_trade(config.country_pair_file),
    )
    panel.save(panel_file)
    return panel


_LINK_COUNTRIES_CACHE: dict = {}


def link_countries(config: ExperimentConfig, panel: RcaPanel) -> tuple[np.ndarray, np.ndarray]:
    """Task 3 countries and their total bilateral trade [year, exporter, importer].

    With config.use_all_countries_for_links: every country and territory in the Atlas country-pair data that has
    reference data (centroid, region), ~230; otherwise the Task 1 panel countries. Cached for the session.
    """
    if not config.use_all_countries_for_links:
        return panel.country_codes.astype(str), panel.partner_export_values
    key = (str(config.country_pair_file), str(config.country_metadata_file), panel.first_year, panel.last_year)
    if key not in _LINK_COUNTRIES_CACHE:
        country_pairs = load_country_pair_trade(config.country_pair_file)
        known_codes = set(load_country_metadata(config.country_metadata_file)["country_code"])
        codes = np.array(sorted((set(country_pairs["country_code"]) | set(country_pairs["partner_code"])) & known_codes))
        overall_trade = scatter_to_dense(
            country_pairs, "country_code", "partner_code", "export_value", codes, codes, panel.first_year, panel.last_year
        )
        overall_trade.setflags(write=False)
        _LINK_COUNTRIES_CACHE[key] = (codes, overall_trade)
    return _LINK_COUNTRIES_CACHE[key]


def load_or_build_external_signals(
    config: ExperimentConfig,
    panel: RcaPanel,
    country_metadata: pd.DataFrame,
    rebuild: bool = False,
    country_codes: Optional[Sequence[str]] = None,
) -> Optional[ExternalSignals]:
    """External signals for `country_codes` (default: the Task 1 panel countries), cached.

    Built once over the Task 1 and the Task 3 countries together and cut to the requested list; rebuilt when a
    source file is added.
    """
    if not config.use_external_signals or not config.external_data_directory.exists():
        return None
    all_codes = sorted(set(panel.country_codes.astype(str)) | set(link_countries(config, panel)[0]))
    signals = None
    if config.external_signals_file.exists() and not rebuild:
        cached = ExternalSignals.load(config.external_signals_file)
        if list(cached.country_codes) == all_codes and set(cached.sources) >= set(_external_sources_on_disk(config)):
            signals = cached
    if signals is None:
        signals = build_external_signals(
            np.array(all_codes), np.arange(panel.first_year, panel.last_year + 1), country_metadata,
            config.external_data_directory,
        )
        if signals is None:
            return None
        signals.save(config.external_signals_file)
    wanted = panel.country_codes.astype(str) if country_codes is None else country_codes
    return signals.subset(list(wanted))


def _external_sources_on_disk(config: ExperimentConfig) -> list[str]:
    return list(find_external_files(config.external_data_directory))  # subfolders count


def build_dataset_splits(
    config: ExperimentConfig, panel: RcaPanel, minimum_value_usd: float, success_threshold: float
) -> DatasetSplits:
    """`success_threshold`: config.task1_success_rca_threshold for Section 1, 1.0 (= $1m link) for Section 2."""
    config.check_splits()
    first_label_year = earliest_origin_year(panel.first_year) + config.horizon_years

    def labeled_sets_for(label_years: Iterable[int]) -> list[LabeledCandidates]:
        return build_labeled_sets(
            panel, label_years, config.horizon_years, minimum_value_usd, config.persistence_years, success_threshold
        )

    return DatasetSplits(
        training_sets=labeled_sets_for(range(first_label_year, config.first_validation_origin_year + 1)),
        validation_sets=labeled_sets_for(config.validation_label_years),
        final_training_sets=labeled_sets_for(range(first_label_year, config.first_test_origin_year + 1)),
        test_sets=labeled_sets_for(config.test_label_years),
    )


def all_link_product_groups(config: ExperimentConfig) -> dict:
    """The studied products first (a code matches the first group whose prefix fits), then the pooled extras."""
    extra_groups = config.pooled_training_product_groups if config.use_pooled_link_model else {}
    return {**config.product_groups, **{name: codes for name, codes in extra_groups.items() if name not in config.product_groups}}


def extract_or_load_product_group_flows(config: ExperimentConfig, force_extraction: bool = False) -> pd.DataFrame:
    """Task 3 data: the product groups cut out of the large bilateral files (slow once, then cached)."""
    product_groups = all_link_product_groups(config)
    if config.product_group_flows_file.exists() and not force_extraction:
        product_group_flows = load_product_group_flows(config.product_group_flows_file)
        missing_groups = set(product_groups) - set(product_group_flows["product_group"].unique())
        if not missing_groups:
            return product_group_flows
        print(f"Cached flows lack {len(missing_groups)} product groups; extracting again (20-60 minutes).")
    bilateral_files = sorted((DATA_DIRECTORY / "raw").glob(config.bilateral_file_pattern))
    return extract_product_groups(bilateral_files, product_groups, config.product_group_flows_file)


def link_share_settings(config: ExperimentConfig) -> tuple[Optional[float], str]:
    """(share, basis) for build_link_panel: None for dollar floors."""
    if config.link_definition == "floor":
        return None, "importer"
    if config.link_definition not in ("importer_share", "either_share"):
        raise ValueError(f"Unknown link_definition {config.link_definition!r}.")
    return config.link_share, "either" if config.link_definition == "either_share" else "importer"


def link_definition_text(config: ExperimentConfig, link_floor_usd: Optional[float] = None) -> str:
    share, basis = link_share_settings(config)
    if share is None:
        return f"a flow of at least ${(link_floor_usd or config.link_floor_usd) / 1e6:g}m a year"
    side = "the importer's imports" if basis == "importer" else "the importer's imports or the exporter's exports"
    return f"a flow of at least {share:.0%} of {side} of the product that year, and at least ${config.link_floor_usd / 1e6:g}m"


def choose_link_floors(
    config: ExperimentConfig, panel: RcaPanel, product_group_flows: pd.DataFrame, product_groups: Iterable[str]
) -> tuple[dict[str, float], pd.DataFrame]:
    """The link floor per product and a table of new links in the validation years for each option.

    Dollar floors (link_definition "floor"): per product, the highest of config.link_floor_choices_usd that still
    leaves at least config.minimum_validation_links_for_floor new links in the validation years (outcomes known by
    the first test forecast, so the choice uses no test information).
    Share-based links: every product uses config.link_floor_usd as the minimum; the table shows the new links for each
    share in config.link_share_choices (chosen = config.link_share).
    """
    country_codes = link_countries(config, panel)[0]
    position = {code: index for index, code in enumerate(country_codes)}
    years = list(range(panel.first_year, panel.last_year + 1))
    not_self = ~np.eye(len(position), dtype=bool)
    configured_share, share_basis = link_share_settings(config)
    rows, floors = [], {}
    for product_group in product_groups:
        flows = product_group_flows[
            (product_group_flows["product_group"] == product_group)
            & product_group_flows["exporter_code"].isin(position) & product_group_flows["importer_code"].isin(position)
            & product_group_flows["year"].between(panel.first_year, panel.last_year)
        ]
        cube = np.zeros((len(years), len(position), len(position)), dtype=np.float32)
        cube[flows["year"].to_numpy() - panel.first_year, flows["exporter_code"].map(position).to_numpy(),
             flows["importer_code"].map(position).to_numpy()] = flows["export_value"].to_numpy()

        def validation_links(threshold: np.ndarray) -> int:
            new_links = 0
            for label_year in config.validation_label_years:
                origin_index = label_year - config.horizon_years - panel.first_year
                label_index = label_year - panel.first_year
                strength = cube / threshold
                is_candidate = (strength[origin_index - 2:origin_index + 1] < ABSENCE_RCA_THRESHOLD).all(axis=0) & not_self
                is_new_link = (is_candidate & (strength[label_index - config.persistence_years + 1:label_index + 1] >= 1).all(axis=0)
                               & (cube[label_index] >= config.link_floor_usd))
                new_links += int(is_new_link.sum())
            return new_links

        if configured_share is None:
            chosen_floor = min(config.link_floor_choices_usd)
            for floor in sorted(config.link_floor_choices_usd):
                new_links = validation_links(link_thresholds(cube, floor, None, share_basis))
                rows.append({"product_group": product_group, "definition": f"${floor / 1e6:g}m", "floor_usd": floor,
                             "validation_new_links": new_links})
                if new_links >= config.minimum_validation_links_for_floor:
                    chosen_floor = max(chosen_floor, floor)
            floors[product_group] = chosen_floor
            chosen_definition = f"${chosen_floor / 1e6:g}m"
        else:
            for share in sorted(set(config.link_share_choices) | {configured_share}):
                rows.append({"product_group": product_group, "definition": f"{share:.0%}", "floor_usd": config.link_floor_usd,
                             "validation_new_links": validation_links(link_thresholds(cube, config.link_floor_usd, share, share_basis))})
            # Reference: the previous definition (per-product dollar floor, chosen by the same 50-link rule)
            previous_floor, previous_links = min(config.link_floor_choices_usd), None
            for floor in sorted(config.link_floor_choices_usd):
                floor_links = validation_links(link_thresholds(cube, floor, None, share_basis))
                if floor_links >= config.minimum_validation_links_for_floor or previous_links is None:
                    previous_floor, previous_links = floor, floor_links
            rows.append({"product_group": product_group, "definition": "previous dollar floor",
                         "floor_usd": previous_floor, "validation_new_links": previous_links})
            floors[product_group] = config.link_floor_usd
            chosen_definition = f"{configured_share:.0%}"
        for row in rows:
            if row["product_group"] == product_group:
                row["chosen"] = row["definition"] == chosen_definition
    table = pd.DataFrame(rows)
    table["studied_product"] = table["product_group"].isin(config.product_groups)
    return floors, table


def build_link_panels(
    config: ExperimentConfig,
    panel: RcaPanel,
    product_group_flows: pd.DataFrame,
    product_groups: Optional[Iterable[str]] = None,
    link_floors: Optional[dict[str, float]] = None,
) -> dict[str, RcaPanel]:
    """One exporter x importer panel per product group (default: the studied products) over the link countries
    (link_countries: all countries, or the Task 1 ones) and the panel years, each with its own link floor (chosen by
    choose_link_floors unless given)."""
    product_groups = list(config.product_groups if product_groups is None else product_groups)
    if link_floors is None:
        link_floors, _ = choose_link_floors(config, panel, product_group_flows, product_groups)
    country_codes, overall_trade = link_countries(config, panel)
    link_share, link_share_basis = link_share_settings(config)
    return {
        product_group: build_link_panel(
            product_group_flows[product_group_flows["product_group"] == product_group],
            country_codes,
            panel.first_year,
            panel.last_year,
            link_floors[product_group],
            partner_export_values=overall_trade,
            link_share=link_share,
            link_share_basis=link_share_basis,
        )
        for product_group in product_groups
    }


# ----- 2. Models -----


@dataclass
class TaskModelSetup:
    """Everything that differs between Task 1 and Task 3; the training code is shared."""

    memory_models: list[StatelessRecommender]
    combiner_table: CombinerFeatureTable
    history_table: FeatureTable
    bpr_factor_counts: Sequence[int]
    gradient_boosting_grid: Sequence[dict]
    selection_metric: str
    transformer_settings: dict = field(default_factory=dict)
    news_table: Optional[FeatureTable] = None  # trade features + external features (None without external data)
    decision_settings: DecisionSettings = field(default_factory=DecisionSettings)
    ensemble_agreement_weight: float = 0.0
    pooled_model: Optional[PooledLinkTrees] = None  # Task 3: one model shared by all products
    basket_tree_candidates: list = field(default_factory=list)  # Task 1: unfitted ExportBasketTrees, one per setting
    ensemble_weighting: str = "shrunk"  # "shrunk" (Section 1), "partially_pooled" (Section 2), "previous"


def create_task1_memory_models(
    panel: RcaPanel, country_metadata: pd.DataFrame, config: Optional[ExperimentConfig] = None
) -> list[StatelessRecommender]:
    """Baselines, memory-based CF and network signals, compared on their own (+ the literature signals)."""
    land_borders = land_border_matrix(panel.country_codes, country_metadata)
    models = [
        AlmostThereBaseline(),
        GlobalTrendBaseline(),
        ProductSpaceDensity("proximity"),
        ProductSpaceDensity("cosine"),
        ProductSpaceDensity("jaccard"),
        CountryNeighbors(neighbor_count=10),
        TradePartnerNeighbors(),
        GeographicNeighbors(land_borders),
        CustomerDemandPull(),
    ]
    if config is not None and config.use_literature_signals:
        models += _literature_signal_models(config)
    return models


def _literature_signal_models(config: ExperimentConfig) -> list[StatelessRecommender]:
    """Sapling Similarity CF (Albora, Rossi Mori & Zaccaria 2023) and directed appearance density (O'Clery et al. 2021)."""
    return [SaplingCollaborativeFiltering(), DirectedAppearanceDensity(horizon_years=config.horizon_years)]


def _literature_feature_components(config: ExperimentConfig) -> list:
    """Tree features from the literature: the two signals above, Fitness/Complexity, past success rates."""
    return [ScoreFeature(model) for model in _literature_signal_models(config)] + [
        FitnessComplexityFeatures(),
        PastActivationRates(
            horizon_years=config.horizon_years, persistence_years=config.persistence_years,
            success_threshold=config.task1_success_rca_threshold, minimum_value_usd=config.minimum_new_export_value_usd,
        ),
    ]


def create_task1_basket_tree_candidates(config: ExperimentConfig) -> list[ExportBasketTrees]:
    """The settings tried on the validation years: with or without leaving the forecast country out of training
    (Albora et al. 2023 found leaving it out best), and with or without the product's own recent RCA."""
    if not config.use_export_basket_trees:
        return []
    return [
        ExportBasketTrees(
            horizon_years=config.horizon_years, persistence_years=config.persistence_years,
            success_threshold=config.task1_success_rca_threshold, minimum_value_usd=config.minimum_new_export_value_usd,
            leave_country_out=leave_country_out, use_own_history=use_own_history,
            fold_count=config.basket_tree_fold_count, related_product_count=config.basket_tree_related_product_count,
            round_count=config.basket_tree_round_count, worker_count=config.basket_tree_worker_count,
        )
        for leave_country_out in (True, False)
        for use_own_history in (True, False)
    ]


def _task1_signal_models(panel: RcaPanel, country_metadata: pd.DataFrame) -> list[StatelessRecommender]:
    land_borders = land_border_matrix(panel.country_codes, country_metadata)
    return [
        AlmostThereBaseline(),
        GlobalTrendBaseline(),
        ProductSpaceDensity("proximity"),
        CountryNeighbors(neighbor_count=10),
        TradePartnerNeighbors(),
        GeographicNeighbors(land_borders),
        CustomerDemandPull(),
    ]


def create_task1_feature_table(panel: RcaPanel, country_metadata: pd.DataFrame) -> CombinerFeatureTable:
    return CombinerFeatureTable(_task1_signal_models(panel, country_metadata))


def create_task1_history_table(
    panel: RcaPanel, country_metadata: pd.DataFrame, config: Optional[ExperimentConfig] = None
) -> FeatureTable:
    """Signals + the pair's own history + country and product context (+ the literature features), for the trees."""
    literature_components = _literature_feature_components(config) if config is not None and config.use_literature_signals else []
    return FeatureTable(
        [ScoreFeature(model) for model in _task1_signal_models(panel, country_metadata)]
        + [PairHistoryFeatures(), RowColumnFeatures()]
        + literature_components
    )


def create_task1_setup(
    config: ExperimentConfig, panel: RcaPanel, country_metadata: pd.DataFrame,
    external_signals: Optional[ExternalSignals] = None,
) -> TaskModelSetup:
    history_table = create_task1_history_table(panel, country_metadata, config)
    memory_models = create_task1_memory_models(panel, country_metadata, config)
    news_table = None
    if external_signals is not None:
        memory_models.append(TradeAgreementMarketAccess(external_signals))
        news_table = trade_and_news_feature_table(
            history_table, [CountryContextFeatures(external_signals), MarketAccessFeatures(external_signals)]
        )
    return TaskModelSetup(
        memory_models=memory_models,
        combiner_table=create_task1_feature_table(panel, country_metadata),
        history_table=history_table,
        bpr_factor_counts=BPR_FACTOR_COUNTS_TO_TRY,
        gradient_boosting_grid=DEFAULT_PARAMETER_GRID,
        selection_metric=config.task1_selection_metric,
        news_table=news_table,
        basket_tree_candidates=create_task1_basket_tree_candidates(config),
        ensemble_weighting="shrunk",
    )


def create_task3_memory_models(gravity_model: Optional[GravityModel] = None) -> list[StatelessRecommender]:
    """The same toolkit on an exporter x importer matrix, plus the overall trade relationship (and gravity)."""
    models = [
        AlmostThereBaseline(),
        GlobalTrendBaseline(),
        ProductSpaceDensity("proximity"),
        CountryNeighbors(neighbor_count=10),
        ExistingTradeRelationship(),
    ]
    if gravity_model is not None:
        models.append(GravityExpectedFlowSignal(gravity_model))
    return models


def create_task3_feature_table() -> CombinerFeatureTable:
    return CombinerFeatureTable(create_task3_memory_models())


def create_task3_link_feature_tables(
    panel: RcaPanel,
    target_link_panels: dict[str, RcaPanel],
    product_group: str,
    country_metadata: pd.DataFrame,
    external_signals: Optional[ExternalSignals] = None,
    gravity_model: Optional[GravityModel] = None,
    link_panel: Optional[RcaPanel] = None,
) -> tuple[FeatureTable, Optional[FeatureTable]]:
    """(trade features, trade + external features or None) for one product; `link_panel` for a pooled extra product.

    Trade: signals, link history, exporter / importer context, geography, trade in the studied products,
    link-prediction scores, supplier concentration, product context.
    External: pair institutions, sanctions and substitution pressure, gravity expected flow.
    """
    link_panel = target_link_panels[product_group] if link_panel is None else link_panel
    other_flow_values = np.zeros_like(link_panel.export_values)
    for other_group, other_panel in target_link_panels.items():
        if other_group != product_group:
            other_flow_values += other_panel.export_values
    land_borders = land_border_matrix(link_panel.country_codes, country_metadata)
    trade_table = FeatureTable(
        [ScoreFeature(model) for model in create_task3_memory_models()]
        + [
            ScoreFeature(RelatedProductLinks(other_flow_values, panel.first_year)),
            PairHistoryFeatures(),
            RowColumnFeatures(),
            PairGeography(link_panel.country_codes, country_metadata, land_borders),
            LinkPredictionHeuristics(),
            SupplierConcentration(),
            ProductContextFeatures(),
        ]
    )
    if external_signals is None:
        return trade_table, None
    news_components = [PairInstitutionFeatures(external_signals), SanctionsAndSubstitution(external_signals)]
    if gravity_model is not None:
        news_components.append(GravityExpectedFlow(gravity_model))
    return trade_table, trade_and_news_feature_table(trade_table, news_components)


def task1_budget_share(config: ExperimentConfig) -> Optional[float]:
    """Section 1: share of the expected new exports to predict (budget mode), or None for the best-F1 threshold."""
    return config.task1_prediction_budget_share if config.task1_decision_mode == "budget" else None


def task3_budget_share(config: ExperimentConfig) -> Optional[float]:
    """Share of the expected new links to predict (budget mode), or None for the threshold rule."""
    return config.task3_prediction_budget_share if config.task3_decision_mode == "budget" else None


def task3_decision_settings(config: ExperimentConfig) -> DecisionSettings:
    return DecisionSettings(
        beta=config.task3_decision_beta,
        minimum_precision=config.task3_minimum_precision,
        precision_confidence_z=config.precision_confidence_z,
        minimum_predictions=config.task3_minimum_validation_predictions,
    )


def create_task3_setup(
    config: ExperimentConfig,
    history_table: FeatureTable,
    news_table: Optional[FeatureTable] = None,
    gravity_model: Optional[GravityModel] = None,
    pooled_model: Optional[PooledLinkTrees] = None,
) -> TaskModelSetup:
    return TaskModelSetup(
        memory_models=create_task3_memory_models(gravity_model),
        combiner_table=create_task3_feature_table(),
        history_table=history_table,
        news_table=news_table,
        bpr_factor_counts=(config.link_bpr_factor_count,),
        gradient_boosting_grid=SMALL_DATA_PARAMETER_GRID,
        selection_metric=config.task3_selection_metric,
        # A few hundred positives per product: a smaller network and more negatives per positive
        transformer_settings=dict(model_width=32, embedding_width=8, negatives_per_positive=50),
        decision_settings=task3_decision_settings(config),
        ensemble_agreement_weight=config.task3_ensemble_agreement_weight,
        pooled_model=pooled_model,
        ensemble_weighting="partially_pooled",
    )


def evaluate_on_labeled_sets(
    model: ExportRecommender,
    panel: RcaPanel,
    labeled_sets: Sequence[LabeledCandidates],
    top_k: int,
) -> dict:
    """Average of the per-year metrics; every set is scored with data up to its own origin year."""
    yearly_summaries = []
    for labeled_set in labeled_sets:
        scores = model.score(labeled_set.candidates, panel.up_to(labeled_set.origin_year))
        yearly_summaries.append(
            summarize_ranking_metrics(labeled_set.labels, scores, labeled_set.candidates.country_indices, top_k)
        )
    return pd.DataFrame(yearly_summaries).mean(numeric_only=True).to_dict()


def run_combiner_ablation(
    config: ExperimentConfig,
    panel: RcaPanel,
    splits: DatasetSplits,
    feature_table: CombinerFeatureTable,
    regularization_strength: Optional[float] = None,
) -> pd.DataFrame:
    """Validation metrics of the combiner with all features and with each feature left out once."""
    validation_view = panel.up_to(config.first_validation_origin_year)
    feature_sets = {"(none)": feature_table.feature_names}
    for removed_feature in feature_table.feature_names:
        feature_sets[removed_feature] = [feature for feature in feature_table.feature_names if feature != removed_feature]

    rows = []
    for removed_feature, kept_features in feature_sets.items():
        combiner = LogisticCombiner(
            feature_table, feature_names=kept_features,
            regularization_strength=config.combiner_regularization_strength if regularization_strength is None else regularization_strength,
        )
        combiner.fit(validation_view, splits.training_sets)
        rows.append({"removed_feature": removed_feature,
                     **evaluate_on_labeled_sets(combiner, panel, splits.validation_sets, config.top_k)})
    ablation = pd.DataFrame(rows)
    all_features_row = ablation.iloc[0]
    ablation["auc_change"] = ablation["mean_row_auc"] - all_features_row["mean_row_auc"]
    ablation["average_precision_change"] = (
        ablation["mean_row_average_precision"] - all_features_row["mean_row_average_precision"]
    )
    return ablation


@dataclass
class TrainingState:
    """What the member training leaves for the ensembles and the decision rules (one section, or one product)."""

    splits: DatasetSplits
    setup: TaskModelSetup
    trained_models: dict[str, ExportRecommender] = field(default_factory=dict)
    validation_rows: list[dict] = field(default_factory=list)
    validation_scores: dict[str, list[np.ndarray]] = field(default_factory=dict)  # ensemble members, validation stage
    all_validation_predictions: dict[str, list[np.ndarray]] = field(default_factory=dict)  # every selected model
    ablation: pd.DataFrame = field(default_factory=pd.DataFrame)
    bpr_name: Optional[str] = None
    members_trained: bool = False  # False when the training years hold no positives (supervised models skipped)
    weight_searches: dict = field(default_factory=dict)  # member names -> search result (each search runs once)

    @property
    def validation_positive_count(self) -> int:
        return sum(int(labeled_set.labels.sum()) for labeled_set in self.splits.validation_sets)

    @property
    def external_members(self) -> set[str]:
        """Members that use external data: the news trees, and the pooled trees when their table includes it."""
        return {NEWS_MODEL_NAME} | ({POOLED_MODEL_NAME} if self.setup.news_table is not None else set())


def _validation_summary(config: ExperimentConfig, splits: DatasetSplits, predictions: Sequence[np.ndarray]) -> dict:
    return pd.DataFrame([
        summarize_ranking_metrics(labeled_set.labels, scores, labeled_set.candidates.country_indices, config.top_k)
        for labeled_set, scores in zip(splits.validation_sets, predictions)
    ]).mean(numeric_only=True).to_dict()


def _add_validation_row(
    config: ExperimentConfig, state: TrainingState, model_name: str, setting: str, selected: bool,
    predictions: Sequence[np.ndarray],
) -> None:
    state.validation_rows.append(
        {"model": model_name, "setting": setting, "selected": selected, **_validation_summary(config, state.splits, predictions)}
    )
    if selected:
        state.all_validation_predictions[model_name] = list(predictions)


def train_members(config: ExperimentConfig, panel: RcaPanel, splits: DatasetSplits, setup: TaskModelSetup) -> TrainingState:
    """Validate every model and tune the trainable ones (the ensemble members), then refit them for testing.

    Order: memory models (evaluated only) -> BPR -> logistic combiner (+ ablation) -> gradient-boosted trees (with and
    without external data; Section 2 also the pooled trees; Section 1 also the export-basket trees) -> sequence
    transformer. Every tried setting goes into the validation table; members keep their validation-stage scores for
    the ensemble weights.
    """
    validation_view = panel.up_to(config.first_validation_origin_year)
    final_training_view = panel.up_to(config.first_test_origin_year)
    selection_metric = setup.selection_metric
    state = TrainingState(splits=splits, setup=setup)

    def validation_predictions(model: ExportRecommender) -> list[np.ndarray]:
        return [model.score(labeled_set.candidates, panel.up_to(labeled_set.origin_year)) for labeled_set in splits.validation_sets]

    def add_validation_row(model_name: str, setting: str, selected: bool, predictions: Sequence[np.ndarray]) -> None:
        _add_validation_row(config, state, model_name, setting, selected, predictions)

    # 1. Memory-based models: nothing to train
    for memory_model in setup.memory_models:
        add_validation_row(memory_model.name, "-", True, validation_predictions(memory_model))
        state.trained_models[memory_model.name] = memory_model

    def keep_best(candidates: list[tuple[ExportRecommender, str, list[np.ndarray]]]) -> ExportRecommender:
        """Every tried setting goes into the validation table; the one with the best validation metric is kept."""
        metrics = [_validation_summary(config, splits, predictions)[selection_metric] for _, _, predictions in candidates]
        best_position = int(np.argmax([np.nan_to_num(metric, nan=-1.0) for metric in metrics]))
        for position, (model, setting, predictions) in enumerate(candidates):
            add_validation_row(model.name, setting, position == best_position, predictions)
        best_model, _, best_predictions = candidates[best_position]
        state.validation_scores[best_model.name] = best_predictions
        return best_model

    # 2. BPR: embedding size x L2 strength chosen on validation; early stopping chooses the number of epochs
    bpr_candidates = []
    for factor_count in setup.bpr_factor_counts:
        for regularization_strength in config.bpr_regularization_strengths:
            bpr_model = BprLatentFactorModel(
                factor_count=factor_count, regularization_strength=regularization_strength, device=config.device
            )
            bpr_model.fit(validation_view, splits.training_sets, splits.validation_sets)
            setting = f"factors={factor_count}, L2={regularization_strength:g}, epochs={bpr_model.selected_epoch_count}"
            bpr_candidates.append((bpr_model, setting, validation_predictions(bpr_model)))
    best_bpr_model = keep_best(bpr_candidates)
    best_bpr_model.fit(final_training_view, splits.final_training_sets)  # fresh embeddings, selected epoch count
    state.trained_models[best_bpr_model.name] = best_bpr_model
    state.bpr_name = best_bpr_model.name

    # The supervised models need positives in the training years
    if not any(labeled_set.labels.any() for labeled_set in splits.training_sets):
        print("No positives in the training years: the supervised models and the ensemble are skipped.")
        return state

    # 3. Logistic combiner (course model): L2 strength chosen on validation, then its drop-one-feature ablation
    combiner_candidates = []
    for regularization_strength in config.combiner_regularization_strengths:
        combiner = LogisticCombiner(setup.combiner_table, regularization_strength=regularization_strength)
        combiner.fit(validation_view, splits.training_sets)
        combiner_candidates.append((combiner, f"C={regularization_strength:g}", validation_predictions(combiner)))
    chosen_combiner_strength = keep_best(combiner_candidates).regularization_strength
    state.ablation = run_combiner_ablation(config, panel, splits, setup.combiner_table, chosen_combiner_strength)
    final_combiner = LogisticCombiner(setup.combiner_table, regularization_strength=chosen_combiner_strength)
    final_combiner.fit(final_training_view, splits.final_training_sets)
    state.trained_models[final_combiner.name] = final_combiner

    # 4. Gradient-boosted trees on the richer feature table (tree size and count chosen on validation)
    def train_boosted_trees(boosted_trees: GradientBoostingRanker) -> None:
        boosted_trees.fit(validation_view, splits.training_sets, splits.validation_sets)
        predictions = validation_predictions(boosted_trees)
        chosen = boosted_trees.selected_parameters
        setting = (f"leaves={chosen['num_leaves']}, min_leaf={chosen['min_child_samples']}, L2={chosen.get('lambda_l2', 1.0):g}, "
                   f"step={chosen.get('learning_rate', 0.05):g}, trees={boosted_trees.selected_round_count}")
        if boosted_trees.direction_forcing != "never":
            setting += ", directions " + ("forced" if "monotone_constraints" in chosen else "free")
        add_validation_row(boosted_trees.name, setting, True, predictions)
        state.validation_scores[boosted_trees.name] = predictions
        boosted_trees.fit(final_training_view, splits.final_training_sets)
        state.trained_models[boosted_trees.name] = boosted_trees

    tree_settings = dict(parameter_grid=setup.gradient_boosting_grid, selection_metric=selection_metric, top_k=config.top_k)
    train_boosted_trees(GradientBoostingRanker(setup.history_table, **tree_settings))
    # 4b. The same trees with the external signals added (models_news)
    if setup.news_table is not None:
        train_boosted_trees(NewsGradientBoostingRanker(
            setup.news_table, **tree_settings, direction_forcing=config.external_direction_forcing))

    # 4c. Task 3: trees learned across many products (trained once, shared by every product)
    if setup.pooled_model is not None:
        pooled_model = setup.pooled_model
        pooled_model.fit(validation_view, splits.training_sets, splits.validation_sets)
        predictions = validation_predictions(pooled_model)
        add_validation_row(pooled_model.name, pooled_model.setting_text(), True, predictions)
        state.validation_scores[pooled_model.name] = predictions
        pooled_model.fit(final_training_view, splits.final_training_sets)
        state.trained_models[pooled_model.name] = pooled_model

    # 4d. Task 1: boosted trees per product on the whole export basket (Albora et al. 2023); the settings (leave the
    # forecast country out of training or not, with or without the product's own recent RCA) are chosen on validation
    if setup.basket_tree_candidates:
        basket_candidates = []
        for basket_trees in setup.basket_tree_candidates:
            print(f"  export-basket trees: {basket_trees.setting_text()}")
            basket_trees.fit(validation_view, splits.training_sets)
            basket_candidates.append((basket_trees, basket_trees.setting_text(), validation_predictions(basket_trees)))
        best_basket_trees = keep_best(basket_candidates)
        del basket_candidates
        for basket_trees in setup.basket_tree_candidates:  # free the settings that lost (thousands of small models)
            if basket_trees is not best_basket_trees:
                basket_trees.boosters = {}
        best_basket_trees.fit(final_training_view, splits.final_training_sets)
        state.trained_models[best_basket_trees.name] = best_basket_trees

    # 5. Sequence transformer over each pair's yearly history: light vs strong regularization (dropout, weight
    # decay) chosen on validation; early stopping chooses the number of epochs
    transformer_candidates = []
    for dropout, weight_decay in config.transformer_regularization_grid:
        transformer = SequenceTransformerRanker(
            selection_metric=selection_metric, top_k=config.top_k, device=config.device,
            dropout=dropout, weight_decay=weight_decay, **setup.transformer_settings,
        )
        transformer.fit(validation_view, splits.training_sets, splits.validation_sets)
        setting = f"dropout={dropout:g}, weight decay={weight_decay:g}, epochs={transformer.selected_epoch_count}"
        transformer_candidates.append((transformer, setting, validation_predictions(transformer)))
    transformer = keep_best(transformer_candidates)
    transformer.fit(final_training_view, splits.final_training_sets)
    state.trained_models[transformer.name] = transformer
    state.members_trained = True
    return state


@dataclass
class EnsembleWeighting:
    """The weights of one ensemble, how they were found, and the weightings that were tried (for the notebook)."""

    weights: dict[str, float]
    description: str
    tried: pd.DataFrame = field(default_factory=pd.DataFrame)


def ensemble_member_sets(state: TrainingState) -> dict[str, list[str]]:
    """Which members each ensemble combines: the final one all of them; the one without external data the others
    (only when some member uses external data); the one with today's weighting rule again all of them."""
    all_members = list(state.validation_scores)
    sets = {}
    if state.external_members & set(all_members):
        sets[TRADE_ENSEMBLE_NAME] = [name for name in all_members if name not in state.external_members]
    sets[FINAL_ENSEMBLE_NAME] = all_members
    sets[PREVIOUS_RULE_ENSEMBLE_NAME] = all_members
    return sets


def _search_table(table: pd.DataFrame, label: str, keep_rows: Optional[int] = None) -> pd.DataFrame:
    return (table.head(keep_rows) if keep_rows else table).assign(weighting=label)


def own_weight_search(config: ExperimentConfig, state: TrainingState, member_names: list[str]) -> tuple[dict, pd.DataFrame]:
    """Grid search of the weights on this section's (or product's) validation years; each member set searched once."""
    key = tuple(member_names)
    if key not in state.weight_searches:
        print(f"  ensemble weights: searching {len(member_names)} members on the validation years")
        state.weight_searches[key] = choose_ensemble_weights(
            {name: state.validation_scores[name] for name in member_names}, state.splits.validation_sets,
            state.setup.selection_metric, config.top_k, config.ensemble_weight_step, state.setup.ensemble_agreement_weight,
        )
    return state.weight_searches[key]


def previous_rule_weighting(config: ExperimentConfig, state: TrainingState, member_names: list[str]) -> EnsembleWeighting:
    """The earlier rule: a weight search on the section's (or product's) own validation years when they hold enough
    positives, otherwise equal weights for every member but BPR."""
    if state.validation_positive_count >= config.minimum_validation_positives_for_weight_search:
        weights, tried = own_weight_search(config, state, member_names)
        return EnsembleWeighting(weights, "searched on the validation years", _search_table(tried, "searched"))
    weights = equal_weights(member_names, excluded=[state.bpr_name])
    return EnsembleWeighting(weights, f"equal weights (only {state.validation_positive_count} validation positives)",
                             pd.DataFrame([{**weights, "weighting": "equal"}]))


def shrunk_weighting(config: ExperimentConfig, state: TrainingState, member_names: list[str]) -> EnsembleWeighting:
    """Section 1: the searched weights pulled towards equal weights (share config.ensemble_weight_shrinkage)."""
    searched = previous_rule_weighting(config, state, member_names)
    if not searched.description.startswith("searched"):
        return searched
    equal = equal_weights(member_names)
    shrinkage = config.ensemble_weight_shrinkage
    weights = mix_weights(searched.weights, equal, 1 - shrinkage)
    tried = pd.concat([pd.DataFrame([{**equal, "weighting": "equal"}]), searched.tried], ignore_index=True)
    return EnsembleWeighting(weights, f"searched on the validation years, then {shrinkage:.0%} of the way to equal weights", tried)


def pooled_weighting_across_groups(
    config: ExperimentConfig, states: dict[str, TrainingState], ensemble_name: str,
) -> Optional[EnsembleWeighting]:
    """Section 2: one weight search over the validation years of every product together (None if they hold fewer
    positives than a search needs, or the products do not share the same members)."""
    member_sets = {group: ensemble_member_sets(state).get(ensemble_name) for group, state in states.items()}
    first_members = next(iter(member_sets.values()))
    if first_members is None or any(members != first_members for members in member_sets.values()):
        return None
    positive_count = sum(state.validation_positive_count for state in states.values())
    if positive_count < config.minimum_validation_positives_for_weight_search:
        return None
    first_state = next(iter(states.values()))
    weights, tried = choose_pooled_ensemble_weights(
        {group: {name: state.validation_scores[name] for name in first_members} for group, state in states.items()},
        {group: state.splits.validation_sets for group, state in states.items()},
        first_state.setup.selection_metric, config.top_k, config.ensemble_weight_step,
        first_state.setup.ensemble_agreement_weight,
    )
    return EnsembleWeighting(weights, f"searched on all {len(states)} products' validation years ({positive_count} positives)",
                             _search_table(tried, "shared across products", keep_rows=20))


def partially_pooled_weighting(
    config: ExperimentConfig, state: TrainingState, member_names: list[str], shared: Optional[EnsembleWeighting],
) -> EnsembleWeighting:
    """Section 2: the product's own searched weights mixed with the shared ones; the product keeps the share
    n / (n + k) of its own weights (n = its validation positives, k = config.task3_ensemble_pooling_strength)."""
    if shared is None:
        return previous_rule_weighting(config, state, member_names)
    own_weights, own_tried = own_weight_search(config, state, member_names)
    positives = state.validation_positive_count
    own_share = positives / (positives + config.task3_ensemble_pooling_strength)
    weights = mix_weights(own_weights, shared.weights, own_share)
    tried = pd.concat([shared.tried, _search_table(own_tried, "this product only", keep_rows=20)], ignore_index=True)
    return EnsembleWeighting(weights, f"{own_share:.0%} this product's own search ({positives} validation positives), "
                                      f"{1 - own_share:.0%} the search across products", tried)


def section_weightings(
    config: ExperimentConfig, state: TrainingState, shared: Optional[dict[str, Optional[EnsembleWeighting]]] = None,
) -> dict[str, EnsembleWeighting]:
    """The weighting of every ensemble of one section (or product), by the section's rule (setup.ensemble_weighting)."""
    weightings = {}
    for ensemble_name, member_names in ensemble_member_sets(state).items():
        if ensemble_name == PREVIOUS_RULE_ENSEMBLE_NAME:
            weightings[ensemble_name] = previous_rule_weighting(config, state, member_names)
        elif state.setup.ensemble_weighting == "shrunk":
            weightings[ensemble_name] = shrunk_weighting(config, state, member_names)
        elif state.setup.ensemble_weighting == "partially_pooled":
            weightings[ensemble_name] = partially_pooled_weighting(
                config, state, member_names, (shared or {}).get(ensemble_name))
        else:
            weightings[ensemble_name] = previous_rule_weighting(config, state, member_names)
    return weightings


def add_ensembles(config: ExperimentConfig, state: TrainingState, weightings: dict[str, EnsembleWeighting]) -> None:
    """Build the rank ensembles with the given weights; their validation scores come from the members' ones."""
    for ensemble_name, weighting in weightings.items():
        ensemble = RankEnsemble({name: state.trained_models[name] for name in weighting.weights}, weighting.weights,
                                name=ensemble_name, agreement_weight=state.setup.ensemble_agreement_weight)
        predictions = [
            ensemble.combine({name: state.validation_scores[name][position] for name in ensemble.weights})
            for position in range(len(state.splits.validation_sets))
        ]
        chosen_metric = _validation_summary(config, state.splits, predictions)[state.setup.selection_metric]
        ensemble.weight_search_table = pd.concat(
            [pd.DataFrame([{**weighting.weights, "weighting": "chosen", state.setup.selection_metric: chosen_metric}]),
             weighting.tried], ignore_index=True)
        weight_text = ", ".join(f"{name} {weight:.2f}" for name, weight in ensemble.weights.items())
        if ensemble.agreement_weight > 0:
            weight_text += f"; agreement weight {ensemble.agreement_weight:.1f}"
        _add_validation_row(config, state, ensemble.name, f"{weighting.description}: {weight_text}", True, predictions)
        state.trained_models[ensemble.name] = ensemble


def fit_decision_rules(state: TrainingState) -> dict[str, DecisionRule]:
    """One decision rule (calibrated probabilities + threshold) per selected model, from its validation predictions."""
    validation_labels = [labeled_set.labels for labeled_set in state.splits.validation_sets]
    if sum(int(labels.sum()) for labels in validation_labels) == 0:
        return {}
    return {
        model_name: DecisionRule.fit(model_name, predictions, validation_labels, state.setup.decision_settings)
        for model_name, predictions in state.all_validation_predictions.items()
    }


def finish_training(state: TrainingState) -> tuple[dict[str, ExportRecommender], pd.DataFrame, pd.DataFrame, dict[str, DecisionRule]]:
    """Decision rules for every selected model, added to the validation table."""
    decision_rules = fit_decision_rules(state)
    validation_table = pd.DataFrame(state.validation_rows)
    if decision_rules:
        # Rules belong to the selected setting of each model only; other settings (e.g. BPR sizes that lost) get
        # empty rule columns from the merge itself (writing NaN into a True/False column fails in pandas 3)
        rule_table = decision_threshold_table(decision_rules).assign(selected=True)
        validation_table["selected"] = validation_table["selected"].astype(bool)
        validation_table = validation_table.merge(rule_table, on=["model", "selected"], how="left")
    return state.trained_models, validation_table, state.ablation, decision_rules


def train_models(
    config: ExperimentConfig,
    panel: RcaPanel,
    splits: DatasetSplits,
    setup: TaskModelSetup,
) -> tuple[dict[str, ExportRecommender], pd.DataFrame, pd.DataFrame, dict[str, DecisionRule]]:
    """Validate every model, tune the trainable ones, build the ensembles, choose decision rules, refit for testing.

    Members first (train_members), then the rank ensembles with the section's weighting rule (Section 1: searched,
    then halfway to equal weights; a second ensemble keeps the earlier rule), then one decision rule per model.
    Returns (models trained on everything known at the first test origin, validation table, ablation table,
    decision rules by model name). Section 2 builds its ensembles after every product's members (run_task3).
    """
    state = train_members(config, panel, splits, setup)
    if state.members_trained:
        add_ensembles(config, state, section_weightings(config, state))
    return finish_training(state)


# ----- 3. Test and walk-forward -----


def run_member_walk_forward(
    config: ExperimentConfig,
    panel: RcaPanel,
    trained_models: dict[str, ExportRecommender],
    minimum_value_usd: float,
    success_threshold: float,
) -> dict[tuple[str, str], list[ForecastRecord]]:
    """Every trained model except the ensembles runs once per update policy, each run starting from the same trained
    state (memory models once, as "stateless"). Returns the yearly forecasts per (model, policy)."""
    records_by_run: dict[tuple[str, str], list[ForecastRecord]] = {}
    for model_name, trained_model in trained_models.items():
        if isinstance(trained_model, RankEnsemble):
            continue
        is_memory_model = isinstance(trained_model, StatelessRecommender)
        for update_policy in ("frozen",) if is_memory_model else UPDATE_POLICIES:
            print(f"  walk-forward: {model_name} ({update_policy})")
            records_by_run[(model_name, "stateless" if is_memory_model else update_policy)] = run_walk_forward(
                copy.deepcopy(trained_model),
                panel,
                first_label_year=min(config.test_label_years),
                last_label_year=config.last_walk_forward_label_year,
                horizon_years=config.horizon_years,
                update_policy=update_policy,
                minimum_export_value_usd=minimum_value_usd,
                persistence_years=config.persistence_years,
                first_learning_decision_year=config.first_learning_decision_year,
                success_threshold=success_threshold,
            )
    return records_by_run


def keep_member_records(
    records_by_run: dict[tuple[str, str], list[ForecastRecord]], member_names: Iterable[str]
) -> dict[tuple[str, str], list[ForecastRecord]]:
    """The forecasts of the ensemble members only, with one shared copy of each year's candidates and labels (the
    same for every model), so that Section 2 can keep them for all products until the ensembles are built."""
    member_names = set(member_names)
    shared_by_year: dict[int, ForecastRecord] = {}
    kept = {}
    for (model_name, policy), records in records_by_run.items():
        if model_name not in member_names:
            continue
        kept_records = []
        for record in records:
            reference = shared_by_year.setdefault(record.label_year, record)
            kept_records.append(ForecastRecord(record.label_year, reference.candidates, record.scores, reference.labels))
        kept[(model_name, policy)] = kept_records
    return kept


def walk_forward_tables(
    config: ExperimentConfig,
    records_by_run: dict[tuple[str, str], list[ForecastRecord]],
    ensembles: dict[str, RankEnsemble],
    decision_rules: dict[str, DecisionRule],
    row_codes: np.ndarray,
    column_codes: np.ndarray,
    keep_top_k_overall: int = 0,
    expected_rates: Optional[dict] = None,
    budget_share: Optional[float] = None,
    row_groups: Optional[dict[str, np.ndarray]] = None,
    row_rates: Optional[dict] = None,
    include_member_runs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Result tables from the members' yearly forecasts (with include_member_runs) and from the ensembles, which are
    not run again: under each policy an ensemble combines the forecasts its members made under that policy.

    Every model's scores become probabilities and predictions with its decision rule (budget mode: share x the
    positives stage 1 expects; with `row_rates`, per row entity, i.e. per country in Section 1). Returns (metrics per
    label year, metrics per row entity, kept forecasts, calibration bins, metrics per row group and label year).
    """
    yearly_tables, row_tables, forecast_tables, calibration_tables, group_tables = [], [], [], [], []
    decision_inputs = dict(expected_rates=expected_rates, budget_share=budget_share, row_rates=row_rates,
                           recorded_budget_shares=config.recorded_budget_shares)

    def add_tables(forecast_records: list[ForecastRecord], model_name: str, policy_label: str, keep_forecasts: bool) -> None:
        decision_rule = decision_rules.get(model_name)
        yearly_metrics, row_metrics, calibration, group_metrics = records_to_tables(
            forecast_records, model_name, policy_label, row_codes, config.top_k, decision_rule,
            row_groups=row_groups, **decision_inputs,
        )
        yearly_tables.append(yearly_metrics)
        row_tables.append(row_metrics)
        calibration_tables.append(calibration)
        group_tables.append(group_metrics)
        if keep_forecasts:
            forecast_tables.append(forecast_table(
                forecast_records, model_name, policy_label, row_codes, column_codes,
                keep_top_k_per_row=config.top_k, keep_top_k_overall=keep_top_k_overall,
                decision_rule=decision_rule, minimum_saved_probability=config.minimum_saved_probability,
                **{name: value for name, value in decision_inputs.items() if name != "recorded_budget_shares"},
            ))

    if include_member_runs:
        for (model_name, policy_label), forecast_records in records_by_run.items():
            add_tables(forecast_records, model_name, policy_label, keep_forecasts=policy_label != "stateless")

    for model_name, ensemble in ensembles.items():
        for update_policy in UPDATE_POLICIES:
            member_records = {member_name: records_by_run[(member_name, update_policy)] for member_name in ensemble.weights}
            first_member_records = next(iter(member_records.values()))
            forecast_records = [
                ForecastRecord(
                    record.label_year,
                    record.candidates,
                    ensemble.combine({name: records[position].scores for name, records in member_records.items()}),
                    record.labels,
                )
                for position, record in enumerate(first_member_records)
            ]
            add_tables(forecast_records, model_name, update_policy, keep_forecasts=True)

    tables = [pd.concat(table_list, ignore_index=True) if table_list else pd.DataFrame()
              for table_list in (yearly_tables, row_tables, forecast_tables, calibration_tables, group_tables)]
    for table in tables:
        if "label_year" in table:
            table["period"] = np.where(table["label_year"].isin(config.test_label_years), "test", "walk_forward")
    return tuple(tables)


def run_walk_forward_experiments(
    config: ExperimentConfig,
    panel: RcaPanel,
    trained_models: dict[str, ExportRecommender],
    minimum_value_usd: float,
    row_codes: np.ndarray,
    column_codes: np.ndarray,
    success_threshold: float,
    decision_rules: dict[str, DecisionRule],
    keep_top_k_overall: int = 0,
    expected_rates: Optional[dict] = None,
    budget_share: Optional[float] = None,
    row_groups: Optional[dict[str, np.ndarray]] = None,
    row_rates: Optional[dict] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Members' walk-forward for every update policy, then the result tables of members and ensembles.

    Returns (metrics per label year, metrics per row entity, kept forecasts of the trained models, calibration bins,
    metrics per row group and label year; the last is empty without `row_groups`).
    """
    records_by_run = run_member_walk_forward(config, panel, trained_models, minimum_value_usd, success_threshold)
    ensembles = {name: model for name, model in trained_models.items() if isinstance(model, RankEnsemble)}
    return walk_forward_tables(
        config, records_by_run, ensembles, decision_rules, row_codes, column_codes, keep_top_k_overall,
        expected_rates, budget_share, row_groups, row_rates,
    )


def decision_threshold_table(decision_rules: dict[str, DecisionRule]) -> pd.DataFrame:
    """Calibration method, threshold and validation precision / recall / F1 of every model."""
    return pd.DataFrame([rule.summary() for rule in decision_rules.values()])


def training_outputs(trained_models: dict[str, ExportRecommender]) -> dict[str, pd.DataFrame]:
    """Training curves, coefficients, feature importance and ensemble weights (keyword arguments for TaskResults).

    Feature importance and ensemble weights have a `model` column: with external data there are two tree models
    (gradient_boosting, gradient_boosting_news) and two ensembles (rank_ensemble_trade, rank_ensemble).
    """
    outputs = {name: pd.DataFrame() for name in (
        "bpr_training_history", "combiner_coefficients", "transformer_training_history",
    )}
    importance_tables, weight_tables = [], []
    for model in trained_models.values():
        if isinstance(model, BprLatentFactorModel):
            outputs["bpr_training_history"] = training_history_table(model.early_stopping_history)
        elif isinstance(model, LogisticCombiner):
            outputs["combiner_coefficients"] = model.coefficient_table()
        elif isinstance(model, (GradientBoostingRanker, PooledLinkTrees, ExportBasketTrees)):
            importance_tables.append(model.feature_importance_table().assign(model=model.name))
        elif isinstance(model, SequenceTransformerRanker):
            outputs["transformer_training_history"] = training_history_table(model.early_stopping_history)
        elif isinstance(model, RankEnsemble):
            weight_tables.append(model.weight_search_table.assign(model=model.name))
    outputs["gradient_boosting_importance"] = pd.concat(importance_tables, ignore_index=True) if importance_tables else pd.DataFrame()
    outputs["ensemble_weights"] = pd.concat(weight_tables, ignore_index=True) if weight_tables else pd.DataFrame()
    return outputs


def level_forecasts(
    config: ExperimentConfig,
    panels: dict[str, RcaPanel],
    minimum_values_usd: dict[str, float],
    success_threshold: float,
    rule_setting: str,
) -> tuple[dict[str, dict[int, Optional[float]]], pd.DataFrame, pd.DataFrame]:
    """Stage 1 of the staged forecast, for one section (one series per panel).

    Returns (expected base rate per series and forecast check year, table of actual vs expected rates for every
    check year, comparison of the rules on check years before testing). The rate of a check year is only used to
    forecast years at least `horizon_years` later, so nothing is known before it could be.
    """
    first_label_year = earliest_origin_year(next(iter(panels.values())).first_year) + config.horizon_years
    label_years = range(first_label_year, config.last_walk_forward_label_year + 1)
    rate_tables = {
        name: yearly_base_rates(panel, label_years, config.horizon_years, minimum_values_usd[name],
                                config.persistence_years, success_threshold)
        for name, panel in panels.items()
    }
    rates = {name: table.set_index("label_year")["rate"] for name, table in rate_tables.items()}
    if rule_setting == "auto":
        rule, rule_errors = choose_level_rule(
            rates, config.horizon_years, range(config.first_level_evaluation_year, config.first_test_origin_year + 1)
        )
    else:
        rule, rule_errors = rule_setting, pd.DataFrame({"rule": [rule_setting], "typical_error": [np.nan], "chosen": [True]})
    expected: dict[str, dict[int, Optional[float]]] = {}
    rows = []
    for name, table in rate_tables.items():
        expected[name] = {}
        for row in table.itertuples(index=False):
            expected_rate = forecast_base_rate(rates[name], row.label_year, config.horizon_years, rule)
            if row.label_year >= min(config.test_label_years):
                expected[name][row.label_year] = expected_rate
            rows.append({"series": name, "label_year": row.label_year, "candidates": row.candidates,
                         "positives": row.positives, "actual_rate": row.rate,
                         "expected_rate": np.nan if expected_rate is None else expected_rate, "rule": rule})
    print(f"Stage 1 (expected number of positives): rule '{rule}'")
    return expected, pd.DataFrame(rows), rule_errors


def run_task1(
    config: ExperimentConfig, panel: RcaPanel, country_metadata: pd.DataFrame,
    external_signals: Optional[ExternalSignals] = None,
) -> TaskResults:
    """New competitive exports: validation, ablation, refit, test 2017-2019 and walk-forward to 2024."""
    splits = build_dataset_splits(
        config, panel, config.minimum_new_export_value_usd, config.task1_success_rca_threshold
    )
    trained_models, validation_metrics, ablation, decision_rules = train_models(
        config, panel, splits, create_task1_setup(config, panel, country_metadata, external_signals)
    )
    return evaluate_task1(config, panel, splits, trained_models, validation_metrics, ablation, decision_rules)


def evaluate_task1(
    config: ExperimentConfig,
    panel: RcaPanel,
    splits: DatasetSplits,
    trained_models: dict[str, ExportRecommender],
    validation_metrics: pd.DataFrame,
    ablation: pd.DataFrame,
    decision_rules: dict[str, DecisionRule],
) -> TaskResults:
    """Task 1 after training: stage 1 (expected share of new exports per check year), test forecasts and walk-forward
    for every update policy, metrics per country group (MSCI World, rest of the world, earlier scope, all)."""
    expected_rates, level_forecast, level_rule_errors = level_forecasts(
        config, {"new_exports": panel}, {"new_exports": config.minimum_new_export_value_usd},
        config.task1_success_rca_threshold, config.task1_level_rule,
    )
    row_groups = country_group_masks(panel, config.first_validation_origin_year, config.minimum_average_country_exports_usd)
    budget_share = task1_budget_share(config)
    country_rates = None
    if budget_share is not None and config.task1_budget_per_country:
        country_rates = row_success_rates(
            panel, range(min(config.test_label_years), config.last_walk_forward_label_year + 1), config.horizon_years,
            config.minimum_new_export_value_usd, config.persistence_years, config.task1_success_rca_threshold,
        )
    metrics_by_year, metrics_by_row, forecasts, calibration, metrics_by_country_group = run_walk_forward_experiments(
        config, panel, trained_models, config.minimum_new_export_value_usd, panel.country_codes, panel.product_codes,
        success_threshold=config.task1_success_rca_threshold, decision_rules=decision_rules,
        expected_rates=expected_rates["new_exports"], budget_share=budget_share, row_groups=row_groups,
        row_rates=country_rates,
    )
    rule_table = decision_threshold_table(decision_rules)
    if budget_share is not None:
        rule_table["threshold_rule"] = rule_table["decision_rule"]  # the best-F1 threshold, still recorded
        rule_table["decision_rule"] = (f"top {budget_share:g} × the new exports stage 1 expects"
                                       + (", split over the countries" if country_rates is not None else ""))
    return TaskResults(
        split_description=splits.describe(), validation_metrics=validation_metrics, combiner_ablation=ablation,
        metrics_by_year=metrics_by_year, metrics_by_row=metrics_by_row, forecasts=forecasts,
        decision_thresholds=rule_table, calibration=calibration,
        level_forecast=level_forecast, level_rule_errors=level_rule_errors,
        metrics_by_country_group=metrics_by_country_group,
        **training_outputs(trained_models),
    )


def run_task3(
    config: ExperimentConfig,
    panel: RcaPanel,
    link_panels: dict[str, RcaPanel],
    country_metadata: pd.DataFrame,
    external_signals: Optional[ExternalSignals] = None,
    product_group_flows: Optional[pd.DataFrame] = None,
) -> TaskResults:
    """New trade links per product group; every table gets a product_group column.

    With config.use_pooled_link_model, the extra products' links are built too and one pooled tree model is
    trained across all products (once) and used for each studied product.
    """
    link_codes = next(iter(link_panels.values())).country_codes
    if external_signals is not None and list(external_signals.country_codes) != list(link_codes):
        external_signals = load_or_build_external_signals(config, panel, country_metadata, country_codes=list(link_codes))
    gravity_model = GravityModel(external_signals) if external_signals is not None and "cepii_gravity" in external_signals.sources else None
    feature_tables = {
        product_group: create_task3_link_feature_tables(
            panel, link_panels, product_group, country_metadata, external_signals, gravity_model
        )
        for product_group in link_panels
    }
    if product_group_flows is None:
        product_group_flows = extract_or_load_product_group_flows(config)
    extra_groups = [group for group in all_link_product_groups(config) if group not in link_panels]
    _, floor_table = choose_link_floors(config, panel, product_group_flows, list(link_panels) + extra_groups)

    pooled_model = None
    if config.use_pooled_link_model and extra_groups:
        extra_panels = build_link_panels(config, panel, product_group_flows, extra_groups)
        pooled_tables = {group: tables[1] if tables[1] is not None else tables[0] for group, tables in feature_tables.items()}
        for group, extra_panel in extra_panels.items():
            trade_table, news_table = create_task3_link_feature_tables(
                panel, link_panels, group, country_metadata, external_signals, gravity_model, link_panel=extra_panel
            )
            pooled_tables[group] = news_table if news_table is not None else trade_table
        pooled_model = PooledLinkTrees(
            {**link_panels, **extra_panels}, pooled_tables, target_products=list(link_panels),
            horizon_years=config.horizon_years, persistence_years=config.persistence_years,
            first_label_year=earliest_origin_year(panel.first_year) + config.horizon_years,
            negative_sample_rate=config.pooled_negative_sample_rate, selection_metric=config.task3_selection_metric,
            top_k=config.top_k,
            direction_forcing=config.external_direction_forcing if external_signals is not None else "never",
        )

    expected_rates, level_forecast, level_rule_errors = level_forecasts(
        config, link_panels, {group: link_panel.link_floor_usd for group, link_panel in link_panels.items()},
        1.0, config.task3_level_rule,
    )

    # Pass 1, per product: train the members, run their walk-forward and keep their forecasts. The ensembles wait
    # until every product's members are known: their weights partly come from all products' validation years.
    table_kwargs = dict(keep_top_k_overall=config.top_k_overall_links, budget_share=task3_budget_share(config))
    states: dict[str, TrainingState] = {}
    member_tables: dict[str, tuple] = {}
    member_records: dict[str, dict] = {}
    for product_group, link_panel in link_panels.items():
        link_floor = link_panel.link_floor_usd
        print(f"Task 3: {product_group} (link = {link_definition_text(config, link_floor)})")
        splits = build_dataset_splits(config, link_panel, link_floor, success_threshold=1.0)
        history_table, news_table = feature_tables[product_group]
        state = train_members(config, link_panel, splits, create_task3_setup(config, history_table, news_table, gravity_model, pooled_model))
        records_by_run = run_member_walk_forward(config, link_panel, state.trained_models, link_floor, success_threshold=1.0)
        member_tables[product_group] = walk_forward_tables(
            config, records_by_run, {}, fit_decision_rules(state), link_codes, link_codes,
            expected_rates=expected_rates[product_group], **table_kwargs,
        )
        member_records[product_group] = keep_member_records(records_by_run, state.validation_scores)
        states[product_group] = state
        for table in feature_tables[product_group]:  # ~0.5 GB per product with all countries; no longer needed
            if table is not None:
                table.clear_cache()

    # Pass 2: ensemble weights (a search over all products' validation years, mixed with each product's own), the
    # ensembles of every product, their decision rules and result tables
    trained_states = {group: state for group, state in states.items() if state.members_trained}
    shared_weightings = {}
    if len(trained_states) > 1:
        for ensemble_name in (FINAL_ENSEMBLE_NAME, TRADE_ENSEMBLE_NAME):
            print(f"Task 3: ensemble weights across products ({ensemble_name})")
            shared_weightings[ensemble_name] = pooled_weighting_across_groups(config, trained_states, ensemble_name)
    tables_by_field: dict[str, list[pd.DataFrame]] = {result_field.name: [] for result_field in fields(TaskResults)}
    for product_group, state in states.items():
        if state.members_trained:
            add_ensembles(config, state, section_weightings(config, state, shared_weightings))
        trained_models, validation_metrics, ablation, decision_rules = finish_training(state)
        ensembles = {name: model for name, model in trained_models.items() if isinstance(model, RankEnsemble)}
        ensemble_tables = walk_forward_tables(
            config, member_records.pop(product_group), ensembles, decision_rules, link_codes, link_codes,
            expected_rates=expected_rates[product_group], include_member_runs=False, **table_kwargs,
        )
        metrics_by_year, metrics_by_row, forecasts, calibration, _ = (
            pd.concat([member_table, ensemble_table], ignore_index=True)
            for member_table, ensemble_table in zip(member_tables.pop(product_group), ensemble_tables)
        )
        rule_table = decision_threshold_table(decision_rules)
        if task3_budget_share(config) is not None:
            rule_table["threshold_rule"] = rule_table["decision_rule"]  # still reported for comparison
            rule_table["decision_rule"] = (f"top {config.task3_prediction_budget_share:g} × the new links stage 1 expects"
                                           " (threshold column: the precision-first alternative)")
        product_tables = TaskResults(
            split_description=state.splits.describe(), validation_metrics=validation_metrics, combiner_ablation=ablation,
            metrics_by_year=metrics_by_year, metrics_by_row=metrics_by_row, forecasts=forecasts,
            decision_thresholds=rule_table, calibration=calibration,
            **training_outputs(trained_models),
        )
        for result_field in fields(TaskResults):
            tables_by_field[result_field.name].append(getattr(product_tables, result_field.name).assign(product_group=product_group))
    results = TaskResults(**{field_name: pd.concat(tables, ignore_index=True) for field_name, tables in tables_by_field.items()})
    results.link_floors = floor_table
    results.level_forecast = level_forecast.rename(columns={"series": "product_group"})
    results.level_rule_errors = level_rule_errors
    return results


# ----- 4. Saving and loading results -----


EXTERNAL_COVERAGE_FILE_NAME = "external_signal_coverage.csv"


def save_external_signal_coverage(config: ExperimentConfig, external_signals: Optional[ExternalSignals]) -> pd.DataFrame:
    """Which external signals the run used and how much of the panel they cover (read by assignment.ipynb)."""
    coverage = describe_external_signals(external_signals)
    config.results_directory.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(config.results_directory / EXTERNAL_COVERAGE_FILE_NAME, index=False)
    return coverage


def load_external_signal_coverage(config: ExperimentConfig) -> pd.DataFrame:
    return _read_result_table(config.results_directory / EXTERNAL_COVERAGE_FILE_NAME)


EXTERNAL_MAPPING_FILE_NAMES = ("external_country_mapping.csv", "external_codes_not_matched.csv")


def save_external_country_mapping(
    config: ExperimentConfig, panel: RcaPanel, country_metadata: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Which country of each external source is which Atlas country (read by assignment.ipynb).

    Returns (one row per Atlas country of either section with what CEPII, the GSDB and the WUI hold for it,
    the codes of each source and of the Atlas data that match nothing, with the reason).
    """
    empty = (pd.DataFrame(), pd.DataFrame())
    if not config.use_external_signals or not config.external_data_directory.exists():
        return empty
    link_codes = list(link_countries(config, panel)[0])
    all_codes = sorted(set(panel.country_codes.astype(str)) | set(link_codes))
    signals = load_or_build_external_signals(config, panel, country_metadata, country_codes=all_codes)
    if signals is None:
        return empty
    country_pairs = load_country_pair_trade(config.country_pair_file)
    atlas_codes = sorted(set(country_pairs["country_code"]) | set(country_pairs["partner_code"]))
    per_country, not_matched = country_mapping_tables(
        signals, country_metadata, config.external_data_directory, panel.country_codes.astype(str), link_codes, atlas_codes,
    )
    config.results_directory.mkdir(parents=True, exist_ok=True)
    for table, file_name in zip((per_country, not_matched), EXTERNAL_MAPPING_FILE_NAMES):
        table.to_csv(config.results_directory / file_name, index=False)
    return per_country, not_matched


def load_external_country_mapping(config: ExperimentConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    return tuple(_read_result_table(config.results_directory / file_name) for file_name in EXTERNAL_MAPPING_FILE_NAMES)


def save_results(config: ExperimentConfig, task_name: str, results: TaskResults) -> None:
    task_directory = config.results_directory / task_name
    task_directory.mkdir(parents=True, exist_ok=True)
    for result_field in fields(TaskResults):
        getattr(results, result_field.name).to_csv(task_directory / RESULT_FILE_NAMES[result_field.name], index=False)
    (task_directory / "experiment_config.json").write_text(json.dumps(asdict(config), indent=2, default=str))


def _read_result_table(file_path: Path) -> pd.DataFrame:
    # Codes such as "0101" (products) must stay text; an empty table (e.g. no ablation) is saved without columns
    text_columns = {"row_code": str, "column_code": str, "product_group": str}
    try:
        return pd.read_csv(file_path, dtype=text_columns, keep_default_na=False, na_values=[""])
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


def load_results(config: ExperimentConfig, task_name: str) -> TaskResults:
    task_directory = config.results_directory / task_name
    return TaskResults(**{
        result_field.name: _read_result_table(task_directory / RESULT_FILE_NAMES[result_field.name])
        for result_field in fields(TaskResults)
    })


def headline_test_table(results: TaskResults, display_names: dict[str, str]) -> pd.DataFrame:
    """Test-period averages (2017-2019) of the validated models, best first."""
    test_metrics = results.metrics_by_year[
        (results.metrics_by_year["period"] == "test")
        & results.metrics_by_year["update_policy"].isin(["frozen", "stateless"])
    ]
    metric_columns = ["mean_row_auc", "mean_row_average_precision", "mean_precision_at_10", "global_auc",
                      "global_average_precision", "base_rate", "threshold_predictions", "threshold_hits",
                      "threshold_precision", "threshold_recall", "threshold_f1"]
    metric_columns = [column for column in metric_columns if column in test_metrics]
    group_columns = ["product_group", "model"] if "product_group" in test_metrics else ["model"]
    table = test_metrics.groupby(group_columns, as_index=False)[metric_columns].mean()
    table.insert(len(group_columns), "model_name", table["model"].map(display_names).fillna(table["model"]))
    return table.sort_values(group_columns[:-1] + ["mean_row_average_precision"],
                             ascending=[True] * (len(group_columns) - 1) + [False], ignore_index=True)


def lift_over_random_table(results: TaskResults, display_names: dict[str, str], top_k: int = 10) -> pd.DataFrame:
    """Test-period precision of each validated model next to what random guessing scores on the same candidates."""
    reference = random_guessing_reference(results.metrics_by_row, top_k)
    test_metrics = results.metrics_by_year[
        (results.metrics_by_year["period"] == "test")
        & results.metrics_by_year["update_policy"].isin(["frozen", "stateless"])
    ]
    group_columns = [column for column in ("product_group",) if column in test_metrics]
    merged = test_metrics.merge(reference, on=group_columns + ["label_year"])
    table = merged.groupby(group_columns + ["model"], as_index=False)[
        ["mean_row_average_precision", "random_mean_row_average_precision",
         f"mean_precision_at_{top_k}", "random_mean_precision_at_k"]
    ].mean()
    table["average_precision_lift"] = table["mean_row_average_precision"] / table["random_mean_row_average_precision"]
    table[f"precision_at_{top_k}_lift"] = table[f"mean_precision_at_{top_k}"] / table["random_mean_precision_at_k"]
    table.insert(len(group_columns), "model_name", table["model"].map(display_names).fillna(table["model"]))
    return table.sort_values(group_columns + ["average_precision_lift"],
                             ascending=[True] * len(group_columns) + [False], ignore_index=True)


def main() -> None:
    config = ExperimentConfig()
    country_metadata = load_country_metadata(config.country_metadata_file)

    panel = load_or_build_panel(config)
    print(f"Panel: {panel.country_count} countries x {panel.product_count} products, {panel.first_year}-{panel.last_year}")
    external_signals = load_or_build_external_signals(config, panel, country_metadata)
    print(save_external_signal_coverage(config, external_signals).round(2).to_string())
    save_external_country_mapping(config, panel, country_metadata)

    task1_results = run_task1(config, panel, country_metadata, external_signals)
    save_results(config, TASK1_NAME, task1_results)
    print(headline_test_table(task1_results, TASK1_DISPLAY_NAMES).round(3).to_string())

    product_group_flows = extract_or_load_product_group_flows(config)
    link_panels = build_link_panels(config, panel, product_group_flows)
    task3_results = run_task3(config, panel, link_panels, country_metadata, external_signals, product_group_flows)
    save_results(config, TASK3_NAME, task3_results)
    print(headline_test_table(task3_results, TASK3_DISPLAY_NAMES).round(3).to_string())


if __name__ == "__main__":
    main()
