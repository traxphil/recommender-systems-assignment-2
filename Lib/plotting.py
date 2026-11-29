"""Charts for the exported notebook (plotly), a shared visual theme, and a source-code viewer.

Visual rules (validated palette, see the README):
    - categorical colours in a fixed order; network views use at most the first three
    - one hue (blue, light -> dark) for magnitudes on maps
    - thin marks (2 px lines, 8 px markers), hairline grid, text in neutral inks, legend for >= 2 series
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as plotly_io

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


def titled(title: str, subtitle: Optional[str] = None) -> str:
    """Title with an optional grey subtitle line."""
    if subtitle is None:
        return f"<b>{title}</b>"
    return f"<b>{title}</b><br><span style='font-size:13px;color:{INK_SECONDARY}'>{subtitle}</span>"


# ----- metric charts -----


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


def plot_country_metric_map(
    country_values: pd.DataFrame,
    value_column: str,
    title: str,
    subtitle: Optional[str] = None,
    color_title: Optional[str] = None,
    country_names: Optional[pd.Series] = None,
    hover_texts: Optional[pd.Series] = None,
    value_range: Optional[tuple[float, float]] = None,
    value_suffix: str = "",
) -> go.Figure:
    """Choropleth of one value per country (`country_code` column with ISO3 codes), single-hue blue ramp.

    `hover_texts` (one per row) replaces the default "country: value" tooltip; `value_range` fixes the colour scale
    (values above its top share the darkest colour, so one tiny country cannot wash out the rest).
    """
    hover_names = country_values["country_code"] if country_names is None else country_values["country_code"].map(country_names).fillna(country_values["country_code"])
    colorbar = dict(title=dict(text=color_title or value_column.replace("_", " "), font=dict(color=INK_SECONDARY)),
                    thickness=12, len=0.6, outlinewidth=0, tickfont=dict(color=INK_SECONDARY), ticksuffix=value_suffix)
    color_limits = {} if value_range is None else dict(zmin=value_range[0], zmax=value_range[1])
    figure = go.Figure(
        go.Choropleth(
            locations=country_values["country_code"],
            z=country_values[value_column],
            text=hover_names if hover_texts is None else hover_texts,
            colorscale=[[position / (len(SEQUENTIAL_BLUE) - 1), color] for position, color in enumerate(SEQUENTIAL_BLUE)],
            marker_line_color=SURFACE,
            marker_line_width=0.5,
            colorbar=colorbar,
            hovertemplate=("%{text}: %{z:.3f}<extra></extra>" if hover_texts is None else "%{text}<extra></extra>"),
            **color_limits,
        )
    )
    figure.update_layout(title=titled(title, subtitle), height=520, margin=dict(l=10, r=10, t=80, b=10))
    return figure


# ----- what became of the new exports -----

# Ordered from "guessed" to "missed": one hue, dark to light, then neutral grey for the rest (sequential, not categorical)
OUTCOME_SEGMENTS = (
    ("predicted_correctly", "Guessed correctly (in our predictions)", SEQUENTIAL_BLUE[5]),
    ("ranked_high_not_predicted", "Not predicted, but in the country's top {ranked_high_within}", SEQUENTIAL_BLUE[2]),
    ("ranked_lower", "Ranked lower", BACKGROUND_MARK),
)


def plot_new_export_outcomes_by_year(
    yearly_outcomes: pd.DataFrame,
    title: str,
    subtitle: Optional[str] = None,
    ranked_high_within: int = 50,
    horizon_years: int = 3,
) -> go.Figure:
    """One stacked bar per check year: that year's new exports, split by how close the forecast came.

    `yearly_outcomes` is indexed by label year with the columns of insights.new_export_outcomes (summed per year).
    The tooltip also gives the predictions made and the correct guesses random lists would have got.
    """
    years = yearly_outcomes.index.to_numpy()
    figure = go.Figure()
    context = np.column_stack([
        yearly_outcomes["new_exports"], yearly_outcomes["predictions"], yearly_outcomes["expected_by_chance"],
    ])
    for column, label_template, color in OUTCOME_SEGMENTS:
        label = label_template.format(ranked_high_within=ranked_high_within)
        shares = yearly_outcomes[column] / yearly_outcomes["new_exports"].where(yearly_outcomes["new_exports"] > 0)
        figure.add_trace(
            go.Bar(
                x=years, y=yearly_outcomes[column], name=label,
                marker=dict(color=color, line=dict(color=SURFACE, width=2)),
                customdata=np.column_stack([shares * 100, context]),
                hovertemplate=(f"<b>%{{x}}</b> · {label}<br>%{{y:,.0f}} of %{{customdata[1]:,.0f}} new exports "
                               "(%{customdata[0]:.0f}%)<br>%{customdata[2]:,.0f} predictions made · "
                               "random lists: %{customdata[3]:.1f} correct<extra></extra>"),
            )
        )
    figure.update_layout(
        title=titled(title, subtitle),
        barmode="stack", barcornerradius=4, bargap=0.35,
        xaxis=dict(title=f"Check year (forecast made {horizon_years} years earlier)", dtick=1),
        yaxis=dict(title="New strong exports"),
        legend=dict(traceorder="normal"),
        height=480,
    )
    return figure
