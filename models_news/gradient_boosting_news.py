"""Boosted trees on the trade features plus the external (news- and institution-based) features.

Same learner, grid search and early stopping as models_trade.gradient_boosting; only the feature table is wider.
Comparing it with the trade-only trees (and the ensemble with it against the ensemble without it) measures what the
external signals add.
"""
from __future__ import annotations

from typing import Sequence

from models_trade.gradient_boosting import DEFAULT_PARAMETER_GRID, GradientBoostingRanker
from models_trade.history_features import FeatureComponent, FeatureTable

NEWS_MODEL_NAME = "gradient_boosting_news"


def trade_and_news_feature_table(trade_feature_table: FeatureTable, news_components: Sequence[FeatureComponent]) -> FeatureTable:
    """A new table with the trade components first and the external components after them (own cache)."""
    return FeatureTable(list(trade_feature_table.components) + list(news_components))


class NewsGradientBoostingRanker(GradientBoostingRanker):
    def __init__(self, feature_table: FeatureTable, parameter_grid: Sequence[dict] = DEFAULT_PARAMETER_GRID, **settings) -> None:
        settings.setdefault("name", NEWS_MODEL_NAME)
        super().__init__(feature_table, parameter_grid=parameter_grid, **settings)
