"""Network figures: the product space (Task 1) and trade networks of single products (Task 3).

Highlight colours follow one rule across all network figures (first three palette slots):
    blue   = predicted and it happened
    orange = predicted, but it did not happen (yet)
    aqua   = happened, but was not predicted
Everything else is drawn in neutral greys, so the predictions are what stands out.
"""
from __future__ import annotations

from typing import Optional, Sequence

import networkx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.sparse.csgraph import minimum_spanning_tree

from Lib.plotting import (
    CATEGORICAL_COLORS,
    INK_SECONDARY,
    SURFACE,
    titled,
)
from Lib.rca_panel import RcaPanel
from models_trade.product_space_density import product_similarity_matrix

PREDICTED_AND_HAPPENED = ("Predicted and happened", CATEGORICAL_COLORS[0])
PREDICTED_NOT_HAPPENED = ("Predicted, did not happen", CATEGORICAL_COLORS[1])
HAPPENED_NOT_PREDICTED = ("Happened, not predicted", CATEGORICAL_COLORS[2])


def _line_coordinates(start_x, start_y, end_x, end_y) -> tuple[list, list]:
    """Many line segments as one trace: coordinates separated by None."""
    line_x, line_y = [], []
    for segment_start_x, segment_start_y, segment_end_x, segment_end_y in zip(start_x, start_y, end_x, end_y):
        line_x += [segment_start_x, segment_end_x, None]
        line_y += [segment_start_y, segment_end_y, None]
    return line_x, line_y


def predicted_mask(forecasts: pd.DataFrame, rank_column: str, top_k: int) -> pd.Series:
    """The threshold decision ("predicted" column) if the forecasts have one, otherwise rank <= top_k."""
    if "predicted" in forecasts:
        return forecasts["predicted"].eq(True)
    return forecasts[rank_column] <= top_k


def prediction_outcomes(
    forecasts: pd.DataFrame,
    top_k_column: str,
    top_k: int,
) -> pd.DataFrame:
    """Label each kept forecast row with its outcome category (or None if neither predicted nor happened)."""
    is_predicted = predicted_mask(forecasts, top_k_column, top_k)
    outcome = pd.Series(None, index=forecasts.index, dtype=object)
    outcome[is_predicted & forecasts["happened"]] = PREDICTED_AND_HAPPENED[0]
    outcome[is_predicted & ~forecasts["happened"]] = PREDICTED_NOT_HAPPENED[0]
    outcome[~is_predicted & forecasts["happened"]] = HAPPENED_NOT_PREDICTED[0]
    return forecasts.assign(outcome=outcome).dropna(subset=["outcome"])


# ----- Task 1: the product space -----


def compute_product_space_layout(
    panel: RcaPanel,
    reference_year: int,
    proximity_threshold: float = 0.55,
    random_seed: int = 7,
    spacing: float = 1.0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Positions of all products and the edges to draw (Hidalgo et al. 2007 construction).

    Edges = maximum spanning tree of the proximity matrix (keeps the network connected)
            + every pair with proximity >= `proximity_threshold`. Layout = force-directed; `spacing` > 1 pushes
            products further apart (networkx's optimal distance k = spacing / sqrt(number of products)).
    Returns (positions with product_code, x, y) and an array of (product index, product index) edges.
    """
    exports_competitively = panel.up_to(reference_year).exports_competitively(reference_year)
    proximity = product_similarity_matrix(exports_competitively, "proximity")

    # Maximum spanning tree = minimum spanning tree of (1 - proximity); +1e-9 keeps zero-distance pairs as edges
    distance = 1.0 - proximity + 1e-9
    np.fill_diagonal(distance, 0.0)  # no self-loops
    spanning_tree = minimum_spanning_tree(distance).tocoo()
    tree_edges = set(zip(spanning_tree.row.tolist(), spanning_tree.col.tolist()))
    strong_rows, strong_columns = np.nonzero(np.triu(proximity >= proximity_threshold, k=1))
    all_edges = np.array(sorted(tree_edges | set(zip(strong_rows.tolist(), strong_columns.tolist()))))

    graph = networkx.Graph()
    graph.add_nodes_from(range(panel.product_count))
    graph.add_weighted_edges_from((int(first), int(second), float(proximity[first, second])) for first, second in all_edges)
    positions = networkx.spring_layout(graph, weight="weight", seed=random_seed, iterations=200,
                                       k=spacing / np.sqrt(panel.product_count))

    layout = pd.DataFrame(
        {
            "product_code": panel.product_codes,
            "x": [positions[product_index][0] for product_index in range(panel.product_count)],
            "y": [positions[product_index][1] for product_index in range(panel.product_count)],
        }
    )
    return layout, all_edges


# ----- Task 3: trade networks of one product -----


def _country_positions(country_codes: Sequence[str], country_metadata: pd.DataFrame) -> pd.DataFrame:
    metadata_by_code = country_metadata.set_index("country_code")
    positions = metadata_by_code.reindex(list(country_codes))[["country_name", "latitude", "longitude"]]
    positions["country_name"] = positions["country_name"].fillna(pd.Series(list(country_codes), index=positions.index))
    return positions


def plot_trade_network_map(
    flow_values: np.ndarray,
    country_codes: np.ndarray,
    country_metadata: pd.DataFrame,
    product_forecasts: pd.DataFrame,
    title: str,
    subtitle: Optional[str] = None,
    top_existing_links: int = 150,
    top_k_overall: int = 30,
    link_floor_usd: float = 1e6,
) -> go.Figure:
    """World map of one product's trade network with the predicted new links of one label year.

    flow_values      : exporter x importer flows (USD) at the origin year, e.g. panel.up_to(t).export_values(t)
    product_forecasts: forecast rows of this product and label year (row_code = exporter, column_code = importer,
                       happened, rank_overall)
    """
    positions = _country_positions(country_codes, country_metadata)
    figure = go.Figure()

    # Existing links: the largest flows at the origin year, thin grey arcs
    exporter_indices, importer_indices = np.nonzero(flow_values >= link_floor_usd)
    largest_first = np.argsort(-flow_values[exporter_indices, importer_indices])[:top_existing_links]
    exporter_codes = country_codes[exporter_indices[largest_first]]
    importer_codes = country_codes[importer_indices[largest_first]]
    line_longitudes, line_latitudes = _line_coordinates(
        positions.loc[exporter_codes, "longitude"], positions.loc[exporter_codes, "latitude"],
        positions.loc[importer_codes, "longitude"], positions.loc[importer_codes, "latitude"],
    )
    figure.add_trace(go.Scattergeo(lon=line_longitudes, lat=line_latitudes, mode="lines", name="Existing trade links",
                                   line=dict(color="#c9c9c9", width=1), opacity=0.6, hoverinfo="skip"))

    # New links: predicted (top-k overall) and/or happened, one trace per outcome
    outcomes = prediction_outcomes(product_forecasts, "rank_overall", top_k_overall)
    for (outcome_name, outcome_color), line_dash, line_width, line_opacity in zip(
        (PREDICTED_AND_HAPPENED, PREDICTED_NOT_HAPPENED, HAPPENED_NOT_PREDICTED),
        ("solid", "dash", "dot"), (2.5, 2, 1.2), (1.0, 0.9, 0.6),
    ):
        outcome_rows = outcomes[outcomes["outcome"] == outcome_name]
        line_longitudes, line_latitudes = _line_coordinates(
            positions.loc[outcome_rows["row_code"], "longitude"], positions.loc[outcome_rows["row_code"], "latitude"],
            positions.loc[outcome_rows["column_code"], "longitude"], positions.loc[outcome_rows["column_code"], "latitude"],
        )
        figure.add_trace(go.Scattergeo(lon=line_longitudes, lat=line_latitudes, mode="lines",
                                       name=f"{outcome_name} ({len(outcome_rows)})", opacity=line_opacity,
                                       line=dict(color=outcome_color, width=line_width, dash=line_dash), hoverinfo="skip"))

    # Countries: size = exports + imports of the product at the origin year
    total_flows = flow_values.sum(axis=1) + flow_values.sum(axis=0)
    is_active = total_flows > 0
    marker_sizes = 4 + 22 * np.sqrt(total_flows[is_active] / max(total_flows.max(), 1.0))
    active_positions = positions.loc[country_codes[is_active]]
    figure.add_trace(go.Scattergeo(
        lon=active_positions["longitude"], lat=active_positions["latitude"], mode="markers", name="Countries",
        marker=dict(size=marker_sizes, color=INK_SECONDARY, opacity=0.85, line=dict(width=1, color=SURFACE)),
        text=active_positions["country_name"], customdata=total_flows[is_active] / 1e6,
        hovertemplate="%{text}<br>exports + imports of this product: $%{customdata:,.0f}m<extra></extra>",
        showlegend=False,
    ))
    figure.update_layout(title=titled(title, subtitle), height=600, margin=dict(l=10, r=10, t=80, b=40),
                         legend=dict(y=0.02, x=0.01, orientation="v", bgcolor="rgba(255,255,255,0.8)"))
    return figure


