"""Charts for the exported notebook (plotly), a shared visual theme, and a source-code viewer.

Visual rules (validated palette, see the README):
    - categorical colours in a fixed order; network views use at most the first three
    - one hue (blue, light -> dark) for magnitudes on maps
    - thin marks (2 px lines, 8 px markers), hairline grid, text in neutral inks, legend for >= 2 series
"""
from __future__ import annotations

import inspect
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as plotly_io
from plotly.subplots import make_subplots

from Lib.torch_training import TrainingHistory

# ----- palette (reference instance of the dataviz skill, light mode) -----
CATEGORICAL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQUENTIAL_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK_PRIMARY = "#191919"
INK_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
AXIS_LINE = "#c2c2c2"
SURFACE = "#ffffff"
NEUTRAL_MARK = "#9a9a9a"
BACKGROUND_MARK = "#dcdcdc"
SHADED_PERIOD = "#f3f3f3"
FONT_FAMILY = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"

# Update policies keep the same colour in every chart
POLICY_COLORS = {"frozen": CATEGORICAL_COLORS[0], "refit": CATEGORICAL_COLORS[1], "adaptive": CATEGORICAL_COLORS[2]}

PROJECT_TEMPLATE_NAME = "export_recommender"


def use_project_theme(renderer: Optional[str] = "vscode+notebook") -> None:
    """Register the project's plotly template and make it the default for every figure.

    renderer "vscode+notebook": interactive in VS Code, and the "notebook" part embeds plotly.js in the
    output, so the figures stay interactive in the HTML export (nbconvert) without an internet connection.
    """
    if renderer is not None:
        plotly_io.renderers.default = renderer
    axis_style = dict(
        gridcolor=GRIDLINE,
        linecolor=AXIS_LINE,
        zeroline=False,
        ticks="",
        tickfont=dict(color=INK_SECONDARY, size=12),
        title=dict(font=dict(color=INK_SECONDARY, size=13)),
        automargin=True,
    )
    template = go.layout.Template()
    template.layout = go.Layout(
        font=dict(family=FONT_FAMILY, color=INK_PRIMARY, size=13),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        colorway=CATEGORICAL_COLORS,
        title=dict(font=dict(size=19, color=INK_PRIMARY), x=0.01, xanchor="left", y=0.97),
        xaxis=axis_style,
        yaxis=axis_style,
        legend=dict(font=dict(color=INK_SECONDARY, size=12), orientation="h", yanchor="top", y=-0.22, x=0),
        hoverlabel=dict(font=dict(family=FONT_FAMILY, size=12), bgcolor=SURFACE, bordercolor=AXIS_LINE),
        margin=dict(l=60, r=30, t=90, b=90),
        height=460,
        geo=dict(
            projection_type="natural earth",
            showframe=False,
            showcoastlines=False,
            showland=True,
            landcolor="#f2f2f2",
            showcountries=True,
            countrycolor=SURFACE,
            countrywidth=0.6,
            showocean=False,
            lataxis_range=[-58, 85],
            bgcolor=SURFACE,
        ),
    )
    template.data.scatter = [go.Scatter(line=dict(width=2), marker=dict(size=8, line=dict(width=2, color=SURFACE)))]
    template.data.bar = [go.Bar(marker=dict(line=dict(width=0)))]
    plotly_io.templates[PROJECT_TEMPLATE_NAME] = template
    plotly_io.templates.default = f"plotly_white+{PROJECT_TEMPLATE_NAME}"


TABLE_HEADER_FILL = "#f3f3f3"
TABLE_HIGHLIGHT_FILL = "#e8f1fc"


def styled_table(
    table: pd.DataFrame,
    formats: Optional[dict] = None,
    caption: Optional[str] = None,
    column_labels: Optional[dict] = None,
    highlight_column: Optional[str] = None,
    highlight_values: Sequence = (),
):
    """A table with fixed, high-contrast colours (dark text on white) that reads the same in VS Code dark mode
    and in the HTML export. Numbers are right-aligned; rows whose `highlight_column` is in `highlight_values`
    are shaded light blue and bold. `formats` maps column names to format strings such as "{:.3f}" or "{:.1%}".
    """
    column_labels = column_labels or {}
    shown = table.rename(columns=column_labels).reset_index(drop=True)
    numeric_columns = [
        column for column in shown.columns
        if pd.api.types.is_numeric_dtype(shown[column]) and not pd.api.types.is_bool_dtype(shown[column])
    ]
    column_formats = {
        column: ("{:,.0f}" if pd.api.types.is_integer_dtype(shown[column]) else "{:,.3f}") for column in numeric_columns
    }
    column_formats.update({column_labels.get(column, column): text for column, text in (formats or {}).items()})
    column_formats = {column: text for column, text in column_formats.items() if column in shown.columns}

    styler = shown.style.hide(axis="index").format(column_formats, na_rep="–")
    styler = styler.set_table_styles(
        [
            {"selector": "", "props": [("border-collapse", "collapse"), ("font-family", FONT_FAMILY), ("font-size", "13px"),
                                       ("background-color", f"{SURFACE} !important"), ("color", f"{INK_PRIMARY} !important"),
                                       ("margin", "8px 0 16px 0")]},
            {"selector": "caption", "props": [("caption-side", "top"), ("text-align", "left"), ("font-weight", "600"),
                                              ("font-size", "15px"), ("color", f"{INK_PRIMARY} !important"),
                                              ("background-color", f"{SURFACE} !important"), ("padding", "8px 12px")]},
            {"selector": "th", "props": [("background-color", f"{TABLE_HEADER_FILL} !important"),
                                         ("color", f"{INK_PRIMARY} !important"), ("font-weight", "600"),
                                         ("text-align", "left"), ("padding", "7px 12px"),
                                         ("border-bottom", f"1px solid {AXIS_LINE}")]},
            {"selector": "td", "props": [("background-color", f"{SURFACE} !important"), ("color", f"{INK_PRIMARY} !important"),
                                         ("padding", "6px 12px"), ("border-bottom", f"1px solid {GRIDLINE}")]},
        ],
        overwrite=True,
    )
    if numeric_columns:
        styler = styler.set_properties(subset=numeric_columns, **{"text-align": "right"})
    if highlight_column is not None:
        key = column_labels.get(highlight_column, highlight_column)
        highlighted = set(highlight_values)
        styler = styler.apply(
            lambda row: [
                f"background-color: {TABLE_HIGHLIGHT_FILL} !important; font-weight: 600" if row[key] in highlighted else ""
                for _ in row
            ],
            axis=1,
        )
    if caption is not None:
        styler = styler.set_caption(caption)
    return styler


def _transparent(hex_color: str, opacity: float) -> str:
    red, green, blue = (int(hex_color[position: position + 2], 16) for position in (1, 3, 5))
    return f"rgba({red}, {green}, {blue}, {opacity})"


def plot_trade_volume(
    yearly_totals: pd.Series,
    title: str,
    subtitle: Optional[str] = None,
    color: str = CATEGORICAL_COLORS[0],
    y_max_trillions: Optional[float] = None,
) -> go.Figure:
    """One exports-per-year series in USD trillion (current prices), labelled at both ends."""
    trillions = yearly_totals.sort_index() / 1e12
    figure = go.Figure(
        go.Scatter(
            x=trillions.index, y=trillions.to_numpy(), mode="lines", line=dict(color=color, width=2.5),
            fill="tozeroy", fillcolor=_transparent(color, 0.12),
            hovertemplate="%{x}: $%{y:.2f} trillion<extra></extra>", showlegend=False,
        )
    )
    for year in (trillions.index[0], trillions.index[-1]):
        figure.add_annotation(
            x=year, y=trillions.loc[year], text=f"${trillions.loc[year]:.1f} tn", showarrow=False,
            yshift=14, xanchor="left" if year == trillions.index[0] else "right",
            font=dict(color=INK_PRIMARY, size=13),
        )
    figure.update_layout(
        title=titled(title, subtitle),
        xaxis=dict(dtick=5),
        yaxis=dict(title="Exports (USD trillion)", range=[0, (y_max_trillions or trillions.max()) * 1.12]),
        height=380,
        margin=dict(l=60, r=30, t=90, b=40),
    )
    return figure


def titled(title: str, subtitle: Optional[str] = None) -> str:
    """Title with an optional grey subtitle line."""
    if subtitle is None:
        return f"<b>{title}</b>"
    return f"<b>{title}</b><br><span style='font-size:13px;color:{INK_SECONDARY}'>{subtitle}</span>"


def show_source(python_object: object) -> None:
    """Display a class or function's source with syntax highlighting.

    Graders only read the exported HTML, so code that lives in Lib/ or Models/ has to be shown this way.
    """
    from IPython.display import Code, display

    display(Code(inspect.getsource(python_object), language="python"))


def training_history_table(history: TrainingHistory) -> pd.DataFrame:
    """Early-stopping history as a table (saved to Data/results/ and plotted in the exported notebook)."""
    epoch_count = len(history.epoch_losses)
    return pd.DataFrame(
        {
            "epoch": range(1, epoch_count + 1),
            "training_loss": history.epoch_losses,
            "validation_score": history.validation_scores[:epoch_count],
            "is_selected_epoch": [epoch == history.best_epoch_count for epoch in range(1, epoch_count + 1)],
        }
    )


# ----- metric charts -----


def _shade_walk_forward(figure: go.Figure, first_walk_forward_year: int, last_year: int, row=None, col=None) -> None:
    subplot_position = {} if row is None else {"row": row, "col": col}
    figure.add_vrect(
        x0=first_walk_forward_year - 0.5,
        x1=last_year + 0.5,
        fillcolor=SHADED_PERIOD,
        line_width=0,
        layer="below",
        **subplot_position,
    )


def plot_metric_timeline(
    metrics_by_year: pd.DataFrame,
    series: Sequence[tuple[str, str, str]],
    metric_column: str = "mean_row_auc",
    title: str = "How well each model ranks the next exports",
    subtitle: Optional[str] = None,
    y_title: str = "Mean AUC per country",
    first_walk_forward_year: Optional[int] = None,
    reference_values: Optional[pd.Series] = None,
    reference_label: str = "Random guessing",
) -> go.Figure:
    """Lines across label years for up to 8 chosen (model, update policy, legend label) series.

    `reference_values` (indexed by label year) adds a dashed grey line, e.g. what random guessing scores.
    """
    if len(series) > len(CATEGORICAL_COLORS):
        raise ValueError("At most 8 series: fold the rest into another chart.")
    figure = go.Figure()
    last_year = int(metrics_by_year["label_year"].max())
    if first_walk_forward_year is not None:
        _shade_walk_forward(figure, first_walk_forward_year, last_year)
        figure.add_annotation(
            x=first_walk_forward_year - 0.4, y=1.02, yref="paper", xanchor="left", showarrow=False,
            text="walk-forward: models may learn each year", font=dict(color=INK_SECONDARY, size=12),
        )

    for series_position, (model_name, update_policy, legend_label) in enumerate(series):
        run_metrics = metrics_by_year[
            (metrics_by_year["model"] == model_name) & (metrics_by_year["update_policy"] == update_policy)
        ].sort_values("label_year")
        figure.add_trace(
            go.Scatter(
                x=run_metrics["label_year"],
                y=run_metrics[metric_column],
                mode="lines+markers",
                name=legend_label,
                line=dict(color=CATEGORICAL_COLORS[series_position]),
                marker=dict(color=CATEGORICAL_COLORS[series_position]),
                hovertemplate=f"{legend_label}<br>%{{x}}: %{{y:.3f}}<extra></extra>",
            )
        )
    if reference_values is not None:
        figure.add_trace(
            go.Scatter(
                x=reference_values.index,
                y=reference_values.to_numpy(),
                mode="lines",
                name=reference_label,
                line=dict(color=NEUTRAL_MARK, width=2, dash="dash"),
                hovertemplate=f"{reference_label}<br>%{{x}}: %{{y:.3f}}<extra></extra>",
            )
        )
    figure.update_layout(
        title=titled(title, subtitle),
        xaxis=dict(title="Label year", dtick=1),
        yaxis=dict(title=y_title, rangemode="tozero" if reference_values is not None else "normal"),
        hovermode="x unified",
    )
    return figure


def plot_policy_comparison(
    metrics_by_year: pd.DataFrame,
    model_names: Sequence[str],
    model_labels: Sequence[str],
    metric_column: str = "mean_row_auc",
    first_walk_forward_year: Optional[int] = None,
    title: str = "Does learning from each new year help?",
    subtitle: Optional[str] = "frozen = trained once; refit = retrained from scratch; adaptive = warm start / recent years weigh more",
    y_title: str = "Mean AUC per row",
) -> go.Figure:
    """Small multiples: one panel per trainable model, one line per update policy (same colour per policy)."""
    figure = make_subplots(rows=1, cols=len(model_names), subplot_titles=list(model_labels), shared_yaxes=True)
    last_year = int(metrics_by_year["label_year"].max())
    for column_position, model_name in enumerate(model_names, start=1):
        if first_walk_forward_year is not None:
            _shade_walk_forward(figure, first_walk_forward_year, last_year, row=1, col=column_position)
        for update_policy, policy_color in POLICY_COLORS.items():
            run_metrics = metrics_by_year[
                (metrics_by_year["model"] == model_name) & (metrics_by_year["update_policy"] == update_policy)
            ].sort_values("label_year")
            figure.add_trace(
                go.Scatter(
                    x=run_metrics["label_year"],
                    y=run_metrics[metric_column],
                    mode="lines+markers",
                    name=update_policy,
                    legendgroup=update_policy,
                    showlegend=column_position == 1,
                    line=dict(color=policy_color),
                    marker=dict(color=policy_color),
                    hovertemplate=f"{update_policy}<br>%{{x}}: %{{y:.3f}}<extra></extra>",
                ),
                row=1,
                col=column_position,
            )
        figure.update_xaxes(dtick=2, row=1, col=column_position)
    figure.update_layout(title=titled(title, subtitle), hovermode="x unified")
    figure.update_yaxes(title_text=y_title, row=1, col=1)
    return figure


def plot_horizontal_bars(
    table: pd.DataFrame,
    label_column: str,
    value_column: str,
    title: str,
    subtitle: Optional[str] = None,
    value_format: str = ".3f",
    x_title: Optional[str] = None,
    highlight_labels: Sequence[str] = (),
) -> go.Figure:
    """Ranked horizontal bars in one colour; optional highlighted bars (e.g. the final model) in slot 2."""
    ordered = table.sort_values(value_column)
    bar_colors = [
        CATEGORICAL_COLORS[1] if label in highlight_labels else CATEGORICAL_COLORS[0] for label in ordered[label_column]
    ]
    figure = go.Figure(
        go.Bar(
            x=ordered[value_column],
            y=ordered[label_column],
            orientation="h",
            marker=dict(color=bar_colors, cornerradius=4),
            width=0.6,
            text=[f"{value:{value_format}}" for value in ordered[value_column]],
            textposition="outside",
            textfont=dict(color=INK_PRIMARY),
            cliponaxis=False,
            hovertemplate="%{y}: %{x:" + value_format + "}<extra></extra>",
        )
    )
    figure.add_vline(x=0, line_color=AXIS_LINE, line_width=1)
    figure.update_layout(
        title=titled(title, subtitle),
        xaxis=dict(title=x_title or value_column.replace("_", " ")),
        yaxis=dict(title=None),
        height=max(320, 42 * len(ordered) + 140),
        showlegend=False,
    )
    return figure


def plot_training_history(
    history_table: pd.DataFrame,
    title: str = "BPR early stopping",
    loss_title: str = "Training loss",
    validation_title: str = "Validation score",
) -> go.Figure:
    """Training loss and validation score per epoch, with the selected epoch marked."""
    selected_epoch = int(history_table.loc[history_table["is_selected_epoch"], "epoch"].iloc[0])
    figure = make_subplots(rows=1, cols=2, subplot_titles=[loss_title, validation_title])
    figure.add_trace(
        go.Scatter(x=history_table["epoch"], y=history_table["training_loss"], mode="lines",
                   line=dict(color=CATEGORICAL_COLORS[0]), showlegend=False,
                   hovertemplate="epoch %{x}: %{y:.3f}<extra></extra>"),
        row=1, col=1,
    )
    figure.add_trace(
        go.Scatter(x=history_table["epoch"], y=history_table["validation_score"], mode="lines",
                   line=dict(color=CATEGORICAL_COLORS[0]), showlegend=False,
                   hovertemplate="epoch %{x}: %{y:.3f}<extra></extra>"),
        row=1, col=2,
    )
    for column_position in (1, 2):
        figure.add_vline(x=selected_epoch, line_color=INK_SECONDARY, line_width=1, row=1, col=column_position)
    figure.add_annotation(x=selected_epoch, y=0.03, yref="y2 domain", xref="x2", text=f"selected epoch {selected_epoch}",
                          showarrow=False, xanchor="left", yanchor="bottom", xshift=4, font=dict(color=INK_SECONDARY, size=12))
    figure.update_xaxes(title_text="Epoch")
    figure.update_layout(title=titled(title, "the validation score peaks while the training loss keeps falling"), height=380)
    return figure


def plot_split_overview(split_description: pd.DataFrame, title: str = "How rare is a lasting new export?") -> go.Figure:
    """Positive rate per label year, coloured by split (train / validation / test)."""
    figure = go.Figure()
    split_order = ["train", "train (final refit only)", "validation", "test"]
    present_splits = [split_name for split_name in split_order if (split_description["split"] == split_name).any()]
    for split_position, split_name in enumerate(present_splits):
        split_rows = split_description[split_description["split"] == split_name]
        figure.add_trace(
            go.Bar(
                x=split_rows["label_year"],
                y=split_rows["positive_rate"] * 100,
                name=split_name,
                marker=dict(color=CATEGORICAL_COLORS[split_position], cornerradius=4),
                customdata=split_rows[["positives", "candidates"]],
                hovertemplate="%{x}: %{y:.2f}% (%{customdata[0]:,} of %{customdata[1]:,} candidates)<extra></extra>",
            )
        )
    figure.update_layout(
        title=titled(title, "share of candidates that become lasting competitive exports"),
        xaxis=dict(title="Label year", dtick=1),
        yaxis=dict(title="Positive rate (%)"),
        bargap=0.35,
    )
    return figure


def plot_reliability(calibration: pd.DataFrame, title: str, subtitle: Optional[str] = None) -> go.Figure:
    """Predicted probability vs how often it actually happened, per probability band (bubble size = candidates)."""
    bands = (
        calibration.assign(weighted_probability=calibration["mean_probability"] * calibration["candidates"])
        .groupby("band", sort=False)
        .agg(weighted_probability=("weighted_probability", "sum"), positives=("positives", "sum"), candidates=("candidates", "sum"))
        .reset_index()
    )
    bands["mean_probability"] = bands["weighted_probability"] / bands["candidates"]
    bands["observed_rate"] = bands["positives"] / bands["candidates"]
    bands = bands.sort_values("mean_probability")
    figure = go.Figure()
    upper = max(bands["mean_probability"].max(), bands["observed_rate"].max()) * 110
    figure.add_trace(go.Scatter(x=[0, upper], y=[0, upper], mode="lines", name="Perfect calibration",
                                line=dict(color=NEUTRAL_MARK, dash="dash", width=2), hoverinfo="skip"))
    figure.add_trace(go.Scatter(
        x=bands["mean_probability"] * 100, y=bands["observed_rate"] * 100, mode="lines+markers", name="Final model",
        line=dict(color=CATEGORICAL_COLORS[0]),
        marker=dict(color=CATEGORICAL_COLORS[0], size=8 + 22 * np.sqrt(bands["candidates"] / bands["candidates"].max())),
        customdata=np.stack([bands["band"], bands["candidates"]], axis=1),
        hovertemplate="probability band %{customdata[0]}<br>predicted %{x:.1f}% · happened %{y:.1f}%"
                      "<br>%{customdata[1]:,} candidates<extra></extra>",
    ))
    figure.update_layout(title=titled(title, subtitle), xaxis=dict(title="Predicted probability (%)", rangemode="tozero"),
                         yaxis=dict(title="Share that happened (%)", rangemode="tozero"))
    return figure


def plot_precision_recall_tradeoff(
    curve: pd.DataFrame,
    title: str,
    subtitle: Optional[str] = None,
    marked_points: Sequence[tuple[str, float, float]] = (),
) -> go.Figure:
    """Share of predictions that came true vs share of new exports caught, as the threshold moves (one line per group).

    `marked_points`: (label, recall, precision) for decision rules to compare, e.g. the chosen threshold and top-10 lists.
    """
    figure = go.Figure()
    for group_position, (group_name, group_curve) in enumerate(curve.groupby("group", sort=False)):
        group_curve = group_curve.sort_values("threshold")
        figure.add_trace(go.Scatter(
            x=group_curve["recall"] * 100, y=group_curve["precision"] * 100, mode="lines", name=group_name,
            line=dict(color=CATEGORICAL_COLORS[group_position]), customdata=group_curve[["threshold", "predictions"]],
            hovertemplate=f"{group_name}<br>threshold %{{customdata[0]:.1%}}: %{{customdata[1]:,}} predictions"
                          "<br>%{x:.1f}% caught · %{y:.1f}% correct<extra></extra>",
        ))
    for point_position, (label, recall, precision) in enumerate(marked_points):
        figure.add_trace(go.Scatter(
            x=[recall * 100], y=[precision * 100], mode="markers+text", name=label, text=[label], textposition="top center",
            textfont=dict(color=INK_PRIMARY, size=12),
            marker=dict(size=12, symbol=("star" if point_position == 0 else "square"), color=INK_PRIMARY,
                        line=dict(width=2, color=SURFACE)),
            hovertemplate=f"{label}<br>%{{x:.1f}}% caught · %{{y:.1f}}% correct<extra></extra>",
        ))
    figure.update_layout(title=titled(title, subtitle), xaxis=dict(title="New exports caught (recall, %)", rangemode="tozero"),
                         yaxis=dict(title="Predictions that came true (precision, %)", rangemode="tozero"))
    return figure


def plot_country_metric_map(
    country_values: pd.DataFrame,
    value_column: str,
    title: str,
    subtitle: Optional[str] = None,
    color_title: Optional[str] = None,
    country_names: Optional[pd.Series] = None,
) -> go.Figure:
    """Choropleth of one value per country (`country_code` column with ISO3 codes), single-hue blue ramp."""
    hover_names = country_values["country_code"] if country_names is None else country_values["country_code"].map(country_names).fillna(country_values["country_code"])
    figure = go.Figure(
        go.Choropleth(
            locations=country_values["country_code"],
            z=country_values[value_column],
            text=hover_names,
            colorscale=[[position / (len(SEQUENTIAL_BLUE) - 1), color] for position, color in enumerate(SEQUENTIAL_BLUE)],
            marker_line_color=SURFACE,
            marker_line_width=0.5,
            colorbar=dict(title=dict(text=color_title or value_column.replace("_", " "), font=dict(color=INK_SECONDARY)),
                          thickness=12, len=0.6, outlinewidth=0, tickfont=dict(color=INK_SECONDARY)),
            hovertemplate="%{text}: %{z:.3f}<extra></extra>",
        )
    )
    figure.update_layout(title=titled(title, subtitle), height=520, margin=dict(l=10, r=10, t=80, b=10))
    return figure
