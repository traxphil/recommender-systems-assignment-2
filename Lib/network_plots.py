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
from plotly.subplots import make_subplots
from scipy.sparse.csgraph import minimum_spanning_tree

from Lib.plotting import (
    AXIS_LINE,
    BACKGROUND_MARK,
    CATEGORICAL_COLORS,
    INK_SECONDARY,
    NEUTRAL_MARK,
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
) -> tuple[pd.DataFrame, np.ndarray]:
    """Positions of all products and the edges to draw (Hidalgo et al. 2007 construction).

    Edges = maximum spanning tree of the proximity matrix (keeps the network connected)
            + every pair with proximity >= `proximity_threshold`. Layout = force-directed.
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
    positions = networkx.spring_layout(graph, weight="weight", seed=random_seed, iterations=200)

    layout = pd.DataFrame(
        {
            "product_code": panel.product_codes,
            "x": [positions[product_index][0] for product_index in range(panel.product_count)],
            "y": [positions[product_index][1] for product_index in range(panel.product_count)],
        }
    )
    return layout, all_edges


def plot_product_space(
    layout: pd.DataFrame,
    edges: np.ndarray,
    product_metadata: pd.DataFrame,
    exported_product_codes: Sequence[str],
    country_forecasts: pd.DataFrame,
    title: str,
    subtitle: Optional[str] = None,
    top_k: int = 10,
    height: int = 720,
) -> go.Figure:
    """The product space with one country's situation and the model's predictions on top.

    `country_forecasts`: forecast rows of one country and label year (columns column_code = product code,
    happened, rank_within_row).
    """
    names = product_metadata.set_index("product_code")["product_name"]
    node_layout = layout.assign(product_name=layout["product_code"].map(names).fillna(layout["product_code"]))
    position_by_code = node_layout.set_index("product_code")

    figure = go.Figure()
    edge_x, edge_y = _line_coordinates(
        node_layout["x"].to_numpy()[edges[:, 0]], node_layout["y"].to_numpy()[edges[:, 0]],
        node_layout["x"].to_numpy()[edges[:, 1]], node_layout["y"].to_numpy()[edges[:, 1]],
    )
    figure.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(color="#ececec", width=1),
                                hoverinfo="skip", showlegend=False))
    figure.add_trace(go.Scatter(
        x=node_layout["x"], y=node_layout["y"], mode="markers", name="Other products",
        marker=dict(color=BACKGROUND_MARK, size=5, line=dict(width=0)),
        text=node_layout["product_name"], hovertemplate="%{text}<extra></extra>",
    ))

    exported_nodes = position_by_code.loc[position_by_code.index.intersection(list(exported_product_codes))]
    figure.add_trace(go.Scatter(
        x=exported_nodes["x"], y=exported_nodes["y"], mode="markers", name="Exports competitively today",
        marker=dict(color=NEUTRAL_MARK, size=7, line=dict(width=1, color=SURFACE)),
        text=exported_nodes["product_name"], hovertemplate="%{text} (exported today)<extra></extra>",
    ))

    outcomes = prediction_outcomes(country_forecasts, "rank_within_row", top_k)
    for (outcome_name, outcome_color), marker_symbol in zip(
        (PREDICTED_AND_HAPPENED, PREDICTED_NOT_HAPPENED, HAPPENED_NOT_PREDICTED), ("star", "circle", "diamond")
    ):
        outcome_codes = outcomes.loc[outcomes["outcome"] == outcome_name, "column_code"]
        outcome_nodes = position_by_code.loc[position_by_code.index.intersection(outcome_codes)]
        figure.add_trace(go.Scatter(
            x=outcome_nodes["x"], y=outcome_nodes["y"], mode="markers", name=outcome_name,
            marker=dict(color=outcome_color, size=13 if marker_symbol == "star" else 11, symbol=marker_symbol,
                        line=dict(width=2, color=SURFACE)),
            text=outcome_nodes["product_name"], hovertemplate=f"%{{text}}<br>{outcome_name}<extra></extra>",
        ))

    figure.update_layout(
        title=titled(title, subtitle),
        xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
        height=height, legend=dict(y=-0.02), margin=dict(l=10, r=10, t=80, b=60),
    )
    return figure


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


def _match_communities(reference_communities: Sequence[set], other_communities: Sequence[set]) -> dict[int, int]:
    """Greedily map each reference community to the most overlapping community of the other year (Jaccard)."""
    candidate_pairs = sorted(
        (
            (len(reference & other) / len(reference | other), reference_position, other_position)
            for reference_position, reference in enumerate(reference_communities)
            for other_position, other in enumerate(other_communities)
        ),
        reverse=True,
    )
    matches, used_other_positions = {}, set()
    for overlap, reference_position, other_position in candidate_pairs:
        if overlap > 0 and reference_position not in matches and other_position not in used_other_positions:
            matches[reference_position] = other_position
            used_other_positions.add(other_position)
    return matches


def plot_trade_network_communities(
    flow_values_by_year: dict[int, np.ndarray],
    country_codes: np.ndarray,
    country_metadata: pd.DataFrame,
    title: str,
    subtitle: Optional[str] = None,
    top_links: int = 250,
    labeled_country_count: int = 12,
    random_seed: int = 3,
) -> go.Figure:
    """Side-by-side force-directed trade networks (e.g. 2019 vs 2024) with their three largest communities.

    Node positions are shared between years, so movement between groups is visible.
    Communities: Louvain modularity (networkx); the three largest of the first year keep their colour in the
    later year through their best-overlapping community. All other communities are grey.
    """
    years = sorted(flow_values_by_year)
    names = _country_positions(country_codes, country_metadata)["country_name"].to_numpy()

    # One graph per year from its largest flows (direction ignored for communities and layout)
    graphs = {}
    for year in years:
        undirected_flows = flow_values_by_year[year] + flow_values_by_year[year].T
        upper_rows, upper_columns = np.nonzero(np.triu(undirected_flows, k=1))
        largest_first = np.argsort(-undirected_flows[upper_rows, upper_columns])[:top_links]
        graph = networkx.Graph()
        graph.add_weighted_edges_from(
            (int(upper_rows[edge]), int(upper_columns[edge]), float(np.log1p(undirected_flows[upper_rows[edge], upper_columns[edge]])))
            for edge in largest_first
        )
        graphs[year] = graph

    union_graph = networkx.compose_all(list(graphs.values()))
    positions = networkx.spring_layout(union_graph, weight="weight", seed=random_seed, iterations=300)

    communities_by_year = {
        year: sorted(networkx.community.louvain_communities(graphs[year], weight="weight", seed=random_seed), key=len, reverse=True)
        for year in years
    }
    reference_communities = communities_by_year[years[0]][:3]

    figure = make_subplots(rows=1, cols=len(years), subplot_titles=[str(year) for year in years],
                           horizontal_spacing=0.03)
    for column_position, year in enumerate(years, start=1):
        graph = graphs[year]
        year_communities = communities_by_year[year]
        colored_communities = (
            {position: year_communities[position] for position in range(len(reference_communities))}
            if year == years[0]
            else {reference_position: year_communities[other_position]
                  for reference_position, other_position in _match_communities(reference_communities, year_communities).items()}
        )
        color_by_node = {node: BACKGROUND_MARK for node in graph.nodes}
        for reference_position, community in colored_communities.items():
            for node in community:
                color_by_node[node] = CATEGORICAL_COLORS[reference_position]

        edge_x, edge_y = _line_coordinates(
            [positions[first][0] for first, second in graph.edges], [positions[first][1] for first, second in graph.edges],
            [positions[second][0] for first, second in graph.edges], [positions[second][1] for first, second in graph.edges],
        )
        figure.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(color="#e2e2e2", width=1),
                                    hoverinfo="skip", showlegend=False), row=1, col=column_position)

        nodes = list(graph.nodes)
        node_strength = np.array([graph.degree(node, weight="weight") for node in nodes])
        labeled_nodes = set(np.array(nodes)[np.argsort(-node_strength)[:labeled_country_count]].tolist())
        figure.add_trace(go.Scatter(
            x=[positions[node][0] for node in nodes], y=[positions[node][1] for node in nodes],
            mode="markers+text",
            text=[country_codes[node] if node in labeled_nodes else "" for node in nodes],
            textposition="top center", textfont=dict(size=10, color=INK_SECONDARY),
            customdata=[names[node] for node in nodes],
            marker=dict(size=6 + 14 * node_strength / max(node_strength.max(), 1e-9),
                        color=[color_by_node[node] for node in nodes], line=dict(width=1, color=SURFACE)),
            hovertemplate="%{customdata}<extra></extra>", showlegend=False,
        ), row=1, col=column_position)

    # Legend entries for the three coloured communities and the grey rest
    for reference_position, community in enumerate(reference_communities):
        largest_members = sorted(community, key=lambda node: -graphs[years[0]].degree(node, weight="weight"))[:3]
        figure.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=10, color=CATEGORICAL_COLORS[reference_position]),
                                    name="Group around " + ", ".join(country_codes[node] for node in largest_members)))
    figure.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=10, color=BACKGROUND_MARK), name="Other groups"))

    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    figure.update_layout(title=titled(title, subtitle), height=620, margin=dict(l=10, r=10, t=90, b=60))
    return figure


def plot_hits_by_year(
    forecasts: pd.DataFrame,
    title: str,
    subtitle: Optional[str] = None,
    rank_column: str = "rank_overall",
    top_k: int = 30,
    happened_label: str = "New links that formed",
    hit_label: Optional[str] = None,
    random_expected_hits: Optional[pd.Series] = None,
) -> go.Figure:
    """Predicted vs actual per label year, measured against random guessing.

    Grey bar  : everything that happened (lasting new links / exports).
    Blue bar  : how many of them were on the model's top-k list(s) three years earlier.
    Dark tick : how many a random list of the same size would have caught (expected value).
    The label on the blue bar is the factor over random guessing.

    `forecasts` holds the rows of one model run (forecast_table keeps every positive).
    Task 3: rank_column="rank_overall" (one list per product). Task 1: rank_column="rank_within_row" (one per country).
    `random_expected_hits` is indexed by label year.
    """
    is_predicted = predicted_mask(forecasts, rank_column, top_k)
    yearly_counts = (
        forecasts.assign(is_hit=forecasts["happened"] & is_predicted, is_predicted=is_predicted)
        .groupby("label_year", as_index=False)
        .agg(happened=("happened", "sum"), hits=("is_hit", "sum"), predictions=("is_predicted", "sum"))
    )
    hit_label = hit_label or ("Correct predictions" if "predicted" in forecasts else f"Correctly predicted (in our top {top_k})")
    figure = go.Figure()
    figure.add_trace(go.Bar(x=yearly_counts["label_year"], y=yearly_counts["happened"], name=happened_label,
                            width=0.7, marker=dict(color=BACKGROUND_MARK, cornerradius=4),
                            hovertemplate="%{x}: %{y:,} happened<extra></extra>"))

    bar_labels = None
    if random_expected_hits is not None:
        random_hits = random_expected_hits.reindex(yearly_counts["label_year"]).to_numpy()
        bar_labels = [f"{hits / expected:.0f}× random" if expected > 0 else "" for hits, expected in zip(yearly_counts["hits"], random_hits)]
    figure.add_trace(go.Bar(x=yearly_counts["label_year"], y=yearly_counts["hits"], name=hit_label,
                            width=0.4, marker=dict(color=CATEGORICAL_COLORS[0], cornerradius=4),
                            text=bar_labels, textposition="outside", textfont=dict(color=INK_SECONDARY, size=11),
                            cliponaxis=False, hovertemplate="%{x}: %{y:,} predicted correctly<extra></extra>"))
    if "predicted" in forecasts:
        figure.add_trace(go.Scatter(
            x=yearly_counts["label_year"], y=yearly_counts["predictions"], mode="lines+markers", name="Predictions made",
            line=dict(color=CATEGORICAL_COLORS[1]), marker=dict(color=CATEGORICAL_COLORS[1]),
            hovertemplate="%{x}: %{y:,} predictions<extra></extra>",
        ))
    if random_expected_hits is not None:
        figure.add_trace(go.Scatter(
            x=yearly_counts["label_year"], y=random_hits, mode="markers", name="Correct by chance (same number of guesses)",
            marker=dict(symbol="line-ew-open", size=34, color=INK_SECONDARY, line=dict(width=3, color=INK_SECONDARY)),
            hovertemplate="%{x}: %{y:.1f} expected by chance<extra></extra>",
        ))
    figure.update_layout(title=titled(title, subtitle), barmode="overlay",
                         xaxis=dict(title="Label year", dtick=1), yaxis=dict(title="Count"))
    return figure


def plot_predicted_link_trajectories(
    product_flows: pd.DataFrame,
    product_forecasts: pd.DataFrame,
    country_metadata: pd.DataFrame,
    label_year: int,
    horizon_years: int,
    title: str,
    subtitle: Optional[str] = None,
    link_count: int = 6,
    link_floor_usd: float = 1e6,
) -> go.Figure:
    """Predicted vs actual over time: the actual flow of the model's top predicted new links.

    One small panel per link (exporter -> importer), log scale. The grey band marks the forecast:
    made at the origin year from data up to then, judged at the label year. Blue = the link formed, orange = not.
    """
    top_predictions = product_forecasts[product_forecasts["label_year"] == label_year].nsmallest(link_count, "rank_overall")
    top_predictions = top_predictions.sort_values("rank_overall")
    names = country_metadata.set_index("country_code")["country_name"]
    column_count = 3
    row_count = int(np.ceil(len(top_predictions) / column_count))
    panel_titles = [
        f"{names.get(exporter, exporter)} → {names.get(importer, importer)}"
        for exporter, importer in zip(top_predictions["row_code"], top_predictions["column_code"])
    ]
    figure = make_subplots(rows=row_count, cols=column_count, subplot_titles=panel_titles, shared_xaxes=True,
                           shared_yaxes=True, vertical_spacing=0.14, horizontal_spacing=0.04)
    origin_year = label_year - horizon_years
    all_years = np.arange(int(product_flows["year"].min()), int(product_flows["year"].max()) + 1)

    for panel_position, prediction in enumerate(top_predictions.itertuples()):
        row_position, column_position = panel_position // column_count + 1, panel_position % column_count + 1
        link_flows = (
            product_flows[(product_flows["exporter_code"] == prediction.row_code) & (product_flows["importer_code"] == prediction.column_code)]
            .groupby("year")["export_value"].sum().reindex(all_years, fill_value=0.0)
        )
        line_color = PREDICTED_AND_HAPPENED[1] if prediction.happened else PREDICTED_NOT_HAPPENED[1]
        figure.add_vrect(x0=origin_year, x1=label_year, fillcolor="#f3f3f3", line_width=0, layer="below",
                         row=row_position, col=column_position)
        figure.add_hline(y=link_floor_usd / 1e6, line_color=AXIS_LINE, line_width=1, line_dash="dot",
                         row=row_position, col=column_position)
        figure.add_trace(go.Scatter(
            x=all_years, y=np.maximum(link_flows.to_numpy() / 1e6, 0.01), mode="lines",
            line=dict(color=line_color, width=2), showlegend=False,
            hovertemplate="%{x}: $%{y:.2f}m<extra></extra>",
        ), row=row_position, col=column_position)

    for outcome_name, outcome_color in (PREDICTED_AND_HAPPENED, PREDICTED_NOT_HAPPENED):
        figure.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=outcome_color, width=2), name=outcome_name))
    figure.update_yaxes(type="log", tickvals=[0.01, 0.1, 1, 10, 100, 1000], ticktext=["0", "0.1", "1", "10", "100", "1000"])
    figure.update_yaxes(title_text="Flow ($m, log)", col=1)
    figure.update_layout(title=titled(title, subtitle), height=300 * row_count + 140, hovermode="x unified")
    return figure


def plot_supplier_shares(
    product_flows: pd.DataFrame,
    country_metadata: pd.DataFrame,
    title: str,
    subtitle: Optional[str] = None,
    importer_codes: Optional[Sequence[str]] = None,
    supplier_count: int = 5,
    reference_year: Optional[int] = None,
) -> go.Figure:
    """Share of each main supplier in a product's imports over time (optionally for a group of importers).

    `product_flows`: rows of one product group (year, exporter_code, importer_code, export_value).
    The suppliers shown are the largest in `reference_year` (default: last year); the rest is "Other".
    """
    flows = product_flows if importer_codes is None else product_flows[product_flows["importer_code"].isin(importer_codes)]
    supplier_totals = flows.groupby(["year", "exporter_code"])["export_value"].sum().unstack("exporter_code", fill_value=0.0)
    supplier_shares = supplier_totals.div(supplier_totals.sum(axis=1), axis=0)
    reference_year = reference_year or int(supplier_shares.index.max())
    main_suppliers = supplier_shares.loc[reference_year].sort_values(ascending=False).index[:supplier_count].tolist()
    names = country_metadata.set_index("country_code")["country_name"]

    figure = go.Figure()
    for supplier_position, supplier_code in enumerate(main_suppliers):
        supplier_name = names.get(supplier_code, supplier_code)
        figure.add_trace(go.Scatter(
            x=supplier_shares.index, y=supplier_shares[supplier_code] * 100, mode="lines+markers", name=supplier_name,
            line=dict(color=CATEGORICAL_COLORS[supplier_position]), marker=dict(color=CATEGORICAL_COLORS[supplier_position]),
            hovertemplate=f"{supplier_name}<br>%{{x}}: %{{y:.1f}}%<extra></extra>",
        ))
    other_share = 1.0 - supplier_shares[main_suppliers].sum(axis=1)
    figure.add_trace(go.Scatter(x=supplier_shares.index, y=other_share * 100, mode="lines", name="All other suppliers",
                                line=dict(color=NEUTRAL_MARK, width=2), hovertemplate="Other<br>%{x}: %{y:.1f}%<extra></extra>"))
    figure.update_layout(title=titled(title, subtitle), xaxis=dict(title="Year", dtick=2),
                         yaxis=dict(title="Share of imports (%)", rangemode="tozero"), hovermode="x unified")
    return figure
