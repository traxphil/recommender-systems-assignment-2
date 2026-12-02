"""Everything the report (assignment.ipynb) shows: loading the saved results, the numbers quoted in the text, and the
charts. The notebook only calls these functions, one per cell, so it reads like a presentation.

Chart style: an "action title" that states the finding, a grey subtitle with units, the legend above the plot and the
source below it. One accent colour (navy) for the model or the group the title talks about; greys for context.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from IPython.display import HTML, Markdown, display
from plotly.subplots import make_subplots

from Lib import insights, network_plots, plotting
from Lib.atlas_loading import load_country_metadata, load_country_pair_trade, load_product_metadata
from Lib.bilateral_extraction import load_product_group_flows
from Lib.evaluation import random_guessing_reference
from Lib.plotting import (BACKGROUND_MARK, INK_PRIMARY, INK_SECONDARY, SEQUENTIAL_BLUE, SURFACE,
                          styled_table, titled)

# ----- colours -----
NAVY = SEQUENTIAL_BLUE[6]        # the model / the group the title is about
BLUE = SEQUENTIAL_BLUE[4]        # a second series of the same family
LIGHT_BLUE = SEQUENTIAL_BLUE[1]  # "close, but not predicted"
GREY = "#b9b9b9"                 # context series
LIGHT_GREY = BACKGROUND_MARK     # what happened / the whole
ORANGE = plotting.CATEGORICAL_COLORS[1]  # predictions that did not come true
GREEN = plotting.CATEGORICAL_COLORS[2]   # happened, not predicted

SOURCE_TRADE = "Source: Growth Lab at Harvard, Atlas of Economic Complexity (HS 1992); own calculations"
SOURCE_MODEL = "Source: Atlas of Economic Complexity (HS 1992); own models"

FINAL_MODEL = "rank_ensemble"
PRODUCT_LABELS = {"crude_oil": "Crude oil", "lng": "LNG", "wheat": "Wheat",
                  "potash_fertilizer": "Potash fertiliser", "integrated_circuits": "Integrated circuits"}


# ----- loading -----


@dataclass
class ReportContext:
    """Everything the report reads, loaded once."""

    config: object
    panel: object
    country_metadata: pd.DataFrame
    country_names: pd.Series
    product_metadata: pd.DataFrame
    task1: object
    task3: object
    product_group_flows: pd.DataFrame
    link_panels: dict
    task1_names: dict
    task3_names: dict

    @property
    def test_years(self) -> list[int]:
        return list(self.config.test_label_years)

    @property
    def walk_forward_years(self) -> list[int]:
        return list(range(self.config.first_walk_forward_label_year, self.config.last_walk_forward_label_year + 1))

    @property
    def all_years(self) -> list[int]:
        return self.test_years + self.walk_forward_years

    @property
    def headline_policy(self) -> str:
        return self.config.headline_update_policy

    @property
    def link_country_codes(self) -> np.ndarray:
        return next(iter(self.link_panels.values())).country_codes

    def name(self, country_code: str) -> str:
        return str(self.country_names.get(country_code, country_code))


def load_context() -> ReportContext:
    """Load the panel, the reference data and the saved results of both sections (nothing is retrained)."""
    from main import (TASK1_DISPLAY_NAMES, TASK1_NAME, TASK3_DISPLAY_NAMES, TASK3_NAME, ExperimentConfig,
                      build_link_panels, load_or_build_panel, load_results)

    plotting.use_project_theme()
    config = ExperimentConfig()
    panel = load_or_build_panel(config)
    country_metadata = load_country_metadata(config.country_metadata_file)
    product_group_flows = load_product_group_flows(config.product_group_flows_file)
    return ReportContext(
        config=config, panel=panel, country_metadata=country_metadata,
        country_names=country_metadata.set_index("country_code")["country_name"],
        product_metadata=load_product_metadata(config.raw_product_file, digit_level=4),
        task1=load_results(config, TASK1_NAME), task3=load_results(config, TASK3_NAME),
        product_group_flows=product_group_flows, link_panels=build_link_panels(config, panel, product_group_flows),
        task1_names=TASK1_DISPLAY_NAMES, task3_names=TASK3_DISPLAY_NAMES,
    )


# ----- small helpers -----


def say(text: str) -> None:
    """Show a paragraph of text (numbers in it come from the saved results)."""
    display(Markdown(text))


def finish(
    figure: go.Figure,
    title: str,
    subtitle: Optional[str] = None,
    source: Optional[str] = SOURCE_MODEL,
    height: Optional[int] = None,
    legend: bool = True,
    source_offset: int = 52,
    legend_lift: int = 0,
) -> go.Figure:
    """Report layout: action title + subtitle with breathing room at the top, legend above the plot, source below.

    `legend_lift` (pixels) raises the legend above subplot titles or notes that sit on top of the plot.
    """
    plot_height = (height or figure.layout.height or 460) - (132 + legend_lift if legend else 104) - (92 if source else 60)
    figure.update_layout(
        title=dict(text=titled(title, subtitle), x=0, xref="container", xanchor="left",
                   y=1, yref="container", yanchor="top", pad=dict(t=26, l=22)),
        margin=dict(t=(132 + legend_lift) if legend else 104, b=92 if source else 60, l=70, r=40),
        showlegend=legend,
        legend=dict(orientation="h", x=0, xanchor="left", y=1.0 + legend_lift / max(plot_height, 1), yanchor="bottom",
                    bgcolor="rgba(0,0,0,0)", font=dict(size=12, color=INK_SECONDARY), traceorder="normal"),
    )
    if height is not None:
        figure.update_layout(height=height)
    if source:
        figure.add_annotation(text=source, xref="paper", yref="paper", x=0, y=0, xanchor="left", yanchor="top",
                              yshift=-source_offset, showarrow=False, font=dict(size=11, color=INK_SECONDARY))
    return figure


def _chapter_rows(table: pd.DataFrame, ctx: ReportContext, years: Sequence[int], model: str = FINAL_MODEL) -> pd.DataFrame:
    """Rows of one model as it was used: frozen for the test years (Chapter 1), retrained each year after (Chapter 2)."""
    rows = table[(table["model"] == model) & table["label_year"].isin(list(years))]
    is_test_year = rows["label_year"].isin(ctx.test_years)
    used = np.where(is_test_year, rows["update_policy"].isin(["frozen", "stateless"]),
                    rows["update_policy"].isin([ctx.headline_policy, "stateless"]))
    return rows[used]


def _as_bool(values: pd.Series) -> pd.Series:
    if values.dtype == bool:
        return values
    return values.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def _shade_walk_forward(figure: go.Figure, ctx: ReportContext, label: bool = True, row=None, col=None) -> None:
    position = {} if row is None else {"row": row, "col": col}
    figure.add_vrect(x0=ctx.walk_forward_years[0] - 0.5, x1=ctx.walk_forward_years[-1] + 0.5, fillcolor="#f2f5fa",
                     line_width=0, layer="below", **position)
    if label:
        figure.add_annotation(x=ctx.walk_forward_years[0] - 0.45, y=1.0, yref="paper", xanchor="left", yanchor="bottom",
                              text="Chapter 2: model retrained every year", showarrow=False,
                              font=dict(size=11, color=INK_SECONDARY))


# ----- key numbers -----


def section1_outcomes(ctx: ReportContext, years: Optional[Sequence[int]] = None) -> pd.DataFrame:
    """New exports per country and check year: guessed, in the country's top 50, ranked lower, predictions, chance."""
    years = list(years or ctx.all_years)
    forecasts = _chapter_rows(ctx.task1.forecasts, ctx, years)
    return insights.new_export_outcomes(forecasts, ctx.task1.metrics_by_row, years, ranked_high_within=50)


def link_yearly(ctx: ReportContext, years: Optional[Sequence[int]] = None) -> pd.DataFrame:
    """Section 2 final model per product and check year: new links, predictions, correct ones, random expectation."""
    years = list(years or ctx.all_years)
    rows = _chapter_rows(ctx.task3.metrics_by_year, ctx, years)
    table = rows[["product_group", "label_year", "positives", "candidates", "threshold_predictions", "threshold_hits",
                  "base_rate", "global_auc", "global_average_precision"]].copy()
    table["expected_by_chance"] = table["threshold_predictions"] * table["base_rate"]
    table["product"] = table["product_group"].map(PRODUCT_LABELS)
    return table.sort_values(["product_group", "label_year"], ignore_index=True)


def key_numbers(ctx: ReportContext) -> dict:
    exports = section1_outcomes(ctx).sum(numeric_only=True)
    links = link_yearly(ctx).sum(numeric_only=True)
    test_rows = _chapter_rows(ctx.task1.metrics_by_year, ctx, ctx.test_years)
    return {
        "new_exports": exports["new_exports"], "guessed": exports["predicted_correctly"],
        "export_lift": exports["predicted_correctly"] / max(exports["expected_by_chance"], 1e-9),
        "top50_share": (exports["predicted_correctly"] + exports["ranked_high_not_predicted"]) / exports["new_exports"],
        "export_predictions_per_year": exports["predictions"] / len(ctx.all_years),
        "new_links": links["positives"], "links_guessed": links["threshold_hits"],
        "link_predictions": links["threshold_predictions"],
        "link_lift": links["threshold_hits"] / max(links["expected_by_chance"], 1e-9),
        "test_auc": test_rows["global_auc"].mean(),
    }


def show_key_numbers(ctx: ReportContext) -> None:
    """Four headline numbers as cards (all from the saved results)."""
    numbers = key_numbers(ctx)
    first, last = ctx.all_years[0], ctx.all_years[-1]
    cards = [
        (f"{numbers['guessed']:,.0f} of {numbers['new_exports']:,.0f}",
         f"new exports of {first}-{last} named correctly, three years ahead: "
         f"{numbers['export_lift']:.0f}× what random lists of the same length find"),
        (f"{numbers['top50_share']:.0%}",
         "of all new exports were among the 50 products the model ranked highest for that country (out of ~1,000)"),
        (f"{numbers['links_guessed']:,.0f} of {numbers['new_links']:,.0f}",
         f"new trade links in crude oil, LNG, wheat, potash and chips named correctly: {numbers['link_lift']:.0f}× random"),
        (f"{numbers['test_auc']:.2f}",
         "AUC on the test years 2017-2019; published models for new exports report 0.68-0.83 (with other definitions)"),
    ]
    card_html = "".join(
        f"<div style='flex:1 1 0;min-width:160px;padding:14px 14px;border-top:4px solid {NAVY};background:#f6f8fb'>"
        f"<div style='font-size:28px;font-weight:700;color:{NAVY};line-height:1.15'>{value}</div>"
        f"<div style='font-size:13px;color:{INK_SECONDARY};margin-top:6px;line-height:1.35'>{label}</div></div>"
        for value, label in cards
    )
    display(HTML(f"<div style='display:flex;gap:12px;flex-wrap:nowrap;margin:8px 0 18px 0;"
                 f"font-family:{plotting.FONT_FAMILY}'>{card_html}</div>"))


# ----- Part 1: the setting -----


def chart_world_exports(ctx: ReportContext) -> go.Figure:
    """World exports since 1995, and the part outside the US, Canada, Europe and Japan (with and without China)."""
    exports_by_country = insights.exports_by_country_and_year(load_country_pair_trade(ctx.config.country_pair_file))
    europe = set(ctx.country_metadata.loc[ctx.country_metadata["region"] == "Europe", "country_code"])
    core = {"USA", "CAN", "JPN"} | europe
    series = [
        ("World", insights.trade_volume_series(exports_by_country), GREY, "solid"),
        ("Outside the US, Canada, Europe and Japan", insights.trade_volume_series(exports_by_country, core), NAVY, "solid"),
        ("... the same without China", insights.trade_volume_series(exports_by_country, core | {"CHN"}), BLUE, "dot"),
    ]
    first_year, last_year = int(series[0][1].index.min()), int(series[0][1].index.max())
    figure = go.Figure()
    for label, values, color, dash in series:
        trillions = values.sort_index() / 1e12
        growth = values[last_year] / values[first_year]
        figure.add_trace(go.Scatter(
            x=trillions.index, y=trillions, mode="lines", name=label, line=dict(color=color, width=3, dash=dash),
            hovertemplate=f"{label}<br>%{{x}}: $%{{y:.1f}} tn<extra></extra>", showlegend=False,
        ))
        figure.add_annotation(x=last_year, y=trillions[last_year], xanchor="left", xshift=8, showarrow=False,
                              text=f"<b>{growth:.1f}×</b> {label}", font=dict(size=12, color=color if color != GREY else INK_SECONDARY))
    world_growth = series[0][1][last_year] / series[0][1][first_year]
    outside_growth = series[1][1][last_year] / series[1][1][first_year]
    outside_share = series[1][1][last_year] / series[0][1][last_year]
    figure.update_layout(xaxis=dict(dtick=5, range=[first_year - 0.5, last_year + 0.5]),
                         yaxis=dict(title="Exports (USD trillion)", rangemode="tozero"), margin_r=280)
    finish(figure, f"World exports grew {world_growth:.1f}-fold since {first_year}; outside the old industrial "
                   f"economies they grew {outside_growth:.1f}-fold",
           f"exports per year, USD trillion, current prices · in {last_year} the countries outside the US, Canada, "
           f"Europe and Japan sold {outside_share:.0%} of world exports", SOURCE_TRADE, height=470, legend=False)
    figure.update_layout(margin_r=300)
    return figure


def chart_export_diversity_map(ctx: ReportContext) -> go.Figure:
    """Map: number of products each country exports competitively (RCA >= 1) in the last year of the data."""
    year = ctx.panel.last_year
    counts = ctx.panel.up_to(year).exports_competitively(year).sum(axis=1)
    table = pd.DataFrame({"country_code": ctx.panel.country_codes, "products": counts})
    names = table["country_code"].map(ctx.country_names).fillna(table["country_code"])
    hover = "<b>" + names + "</b><br>" + table["products"].map("{:,.0f}".format) + " products with RCA ≥ 1"
    leaders = table.sort_values("products", ascending=False).head(3)
    figure = plotting.plot_country_metric_map(table, "products", "", color_title="Products", hover_texts=hover)
    leader_text = ", ".join(f"{ctx.name(code)} ({value:,.0f})" for code, value in zip(leaders["country_code"], leaders["products"]))
    share_below_100 = (table["products"] < 100).mean()
    return finish(figure, f"A few economies export hundreds of products competitively; {share_below_100:.0%} of countries "
                          f"export fewer than 100",
                  f"number of products (out of {ctx.panel.product_count:,}) with RCA ≥ 1 in {year} · most: {leader_text}",
                  SOURCE_TRADE, height=560, legend=False, source_offset=4)


def chart_forecast_design(ctx: ReportContext) -> go.Figure:
    """One row per check year: the data known at the forecast date and the three-year horizon."""
    horizon = ctx.config.horizon_years
    first_data_year = ctx.panel.first_year
    figure = go.Figure()
    for label_year in ctx.all_years:
        origin = label_year - horizon
        is_test = label_year in ctx.test_years
        row_label = f"Checked in {label_year}"
        color = NAVY if is_test else BLUE
        figure.add_trace(go.Scatter(x=[first_data_year, origin], y=[row_label, row_label], mode="lines",
                                    line=dict(color=LIGHT_GREY, width=10), showlegend=False, hoverinfo="skip"))
        figure.add_trace(go.Scatter(x=[origin, label_year], y=[row_label, row_label], mode="lines+markers",
                                    line=dict(color=color, width=4), marker=dict(size=[9, 12], symbol=["circle", "diamond"], color=color),
                                    showlegend=False,
                                    hovertemplate=f"forecast made in {origin} with data up to {origin}, checked in {label_year}<extra></extra>"))
    figure.add_annotation(x=first_data_year + 1, y=1.0, yref="paper", yanchor="bottom", xanchor="left", showarrow=False,
                          text="grey: years the forecast may use", font=dict(size=11, color=INK_SECONDARY))
    for years, text, color in ((ctx.test_years, f"<b>Chapter 1</b><br>one model, trained on data<br>up to "
                                f"{min(ctx.test_years) - horizon}, never updated", NAVY),
                               (ctx.walk_forward_years, "<b>Chapter 2</b><br>the model is retrained<br>every year with the newest data", BLUE)):
        figure.add_annotation(x=1.02, xref="paper", y=f"Checked in {years[len(years) // 2]}", xanchor="left", showarrow=False,
                              align="left", text=text, font=dict(size=12, color=color))
    figure.update_layout(xaxis=dict(range=[first_data_year - 0.5, ctx.all_years[-1] + 0.5], dtick=5, showgrid=False),
                         yaxis=dict(autorange="reversed", showgrid=False, title=None))
    finish(figure, "Every forecast looks three years ahead and only uses what was known on the day it was made",
           f"one row per check year · ● forecast made · ◆ checked · settings were chosen earlier, on check years "
           f"{min(ctx.config.validation_label_years)}-{max(ctx.config.validation_label_years)}", None, height=440, legend=False)
    figure.update_layout(margin_r=250)
    return figure


MODEL_OVERVIEW = [
    ("Single signals", "Almost there, product-space density, similar countries, trading partners, neighbours, "
     "customer demand, global trend", "memory-based recommenders: item-item and user-user similarity"),
    ("Literature signals", "Sapling Similarity, directed appearance density (Eco Space), Fitness and Complexity",
     "collaborative filtering from the economic-complexity literature"),
    ("BPR latent factors", "country and product embeddings trained to rank new exports above the rest",
     "Bayesian personalised ranking (implicit feedback)"),
    ("Logistic combiner", "a linear model on the signals above", "feature-based classification"),
    ("Gradient-boosted trees", "all signals plus each pair's own history and country and product dynamics",
     "learning-to-rank with engineered features"),
    ("Boosted trees + external data", "the same trees with trade agreements, sanctions, gravity and uncertainty",
     "side information / context"),
    ("Export-basket trees", "one small tree model per product on the whole export basket (Albora et al. 2023)",
     "supervised relatedness"),
    ("Sequence transformer", "self-attention over each pair's last eight years", "sequence-aware recommendation (SASRec)"),
    ("Ensemble (final model)", "weighted average of the members' ranks", "ensembling"),
]


def table_models() -> object:
    table = pd.DataFrame(MODEL_OVERVIEW, columns=["model", "what_it_looks_at", "recommender_idea"])
    return styled_table(table, column_labels={"model": "Model", "what_it_looks_at": "What it looks at",
                                              "recommender_idea": "Recommender-systems idea"},
                        caption="The models, from simple signals to the final ensemble (details: model-documentation.ipynb)")


# ----- Chapter 1: new exports -----


def _left_align_subplot_titles(figure: go.Figure) -> None:
    """Subplot titles start at the left edge of their panel, in the subtitle grey."""
    layout_json = figure.layout.to_plotly_json()
    starts = sorted(value["domain"][0] for key, value in layout_json.items() if key.startswith("xaxis") and "domain" in value)
    for annotation, start in zip(sorted(figure.layout.annotations, key=lambda item: item.x), starts):
        annotation.update(x=start, xanchor="left", font=dict(size=13, color=INK_SECONDARY))


def _horizontal_bars(labels, values, texts, colors, x_title, hover=None) -> go.Figure:
    figure = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker=dict(color=colors, cornerradius=4), width=0.62, text=texts,
        textposition="outside", textfont=dict(color=INK_PRIMARY, size=12), cliponaxis=False,
        hovertemplate=hover or "%{y}: %{x:.3f}<extra></extra>",
    ))
    figure.update_layout(xaxis=dict(title=x_title, showgrid=False, showticklabels=False, zeroline=False),
                         yaxis=dict(title=None, showgrid=False), height=max(330, 40 * len(labels) + 210), bargap=0.3)
    return figure


def chart_signal_lift(ctx: ReportContext) -> go.Figure:
    """Each single signal's average precision per country divided by what a random ranking scores (test years)."""
    from main import lift_over_random_table

    lift = lift_over_random_table(ctx.task1, ctx.task1_names, ctx.config.top_k)
    stateless = set(ctx.task1.metrics_by_year.loc[ctx.task1.metrics_by_year["update_policy"] == "stateless", "model"])
    single = lift[lift["model"].isin(stateless)].sort_values("average_precision_lift")
    best = single.iloc[-1]
    colors = [NAVY if model == best["model"] else GREY for model in single["model"]]
    figure = _horizontal_bars(single["model_name"], single["average_precision_lift"],
                              [f"{value:.1f}×" for value in single["average_precision_lift"]], colors,
                              "average precision per country ÷ random ranking", "%{y}: %{x:.1f}× random<extra></extra>")
    figure.add_vline(x=1, line=dict(color=INK_SECONDARY, width=1, dash="dot"))
    figure.add_annotation(x=1, y=1.0, yref="paper", yanchor="bottom", text="random", showarrow=False,
                          font=dict(size=11, color=INK_SECONDARY))
    beating = int((single["average_precision_lift"] > 1).sum())
    return finish(figure, f"{beating} of {len(single)} simple signals beat random guessing; the best, "
                          f"{best['model_name'].lower()}, by {best['average_precision_lift']:.1f}×",
                  f"test forecasts made in {min(ctx.test_years) - 3}-{max(ctx.test_years) - 3}, checked "
                  f"{min(ctx.test_years)}-{max(ctx.test_years)} · average precision per country ÷ what a random "
                  "ranking of the same candidates scores", legend=False)


def chart_model_quality(ctx: ReportContext) -> go.Figure:
    """Average precision per country of the learned models and the best single signals (test years)."""
    from main import headline_test_table

    table = headline_test_table(ctx.task1, ctx.task1_names)
    stateless = set(ctx.task1.metrics_by_year.loc[ctx.task1.metrics_by_year["update_policy"] == "stateless", "model"])
    learned = table[~table["model"].isin(stateless) & (table["model"] != "rank_ensemble_previous_rule")]
    best_single = table[table["model"].isin(stateless)].head(3)
    shown = pd.concat([learned, best_single]).sort_values("mean_row_average_precision")
    random_ap = random_guessing_reference(ctx.task1.metrics_by_row, ctx.config.top_k)
    random_ap = random_ap[random_ap["label_year"].isin(ctx.test_years)]["random_mean_row_average_precision"].mean()
    colors = [NAVY if model == FINAL_MODEL else (GREY if model in stateless else BLUE) for model in shown["model"]]
    figure = _horizontal_bars(shown["model_name"], shown["mean_row_average_precision"],
                              [f"{value:.3f}" for value in shown["mean_row_average_precision"]], colors,
                              "average precision per country")
    figure.add_vline(x=random_ap, line=dict(color=INK_SECONDARY, width=1, dash="dot"))
    figure.add_annotation(x=random_ap, y=1.0, yref="paper", yanchor="bottom", xanchor="left",
                          text=f"random: {random_ap:.3f}", showarrow=False, font=dict(size=11, color=INK_SECONDARY))
    final = table.set_index("model").loc[FINAL_MODEL]
    return finish(figure, f"The ensemble ranks each country's next exports best: average precision "
                          f"{final['mean_row_average_precision']:.3f}, {final['mean_row_average_precision'] / random_ap:.0f}× random",
                  f"test forecasts checked {min(ctx.test_years)}-{max(ctx.test_years)} · navy: final model · blue: "
                  "learned models · grey: the three best single signals", legend=False)


PUBLISHED_RESULTS = [
    ("Albora et al. 2023, XGBoost", "RCA ≤ 0.25 for years, then RCA ≥ 1", 5, 0.0062, 0.676, 0.043, 0.029),
    ("Albora et al. 2023, random forest", "RCA ≤ 0.25 for years, then RCA ≥ 1", 5, 0.0062, 0.697, 0.039, 0.026),
    ("Fessina et al. 2024, best model", "RCA < 0.25, then RCA ≥ 1", 5, np.nan, 0.698, 0.039, np.nan),
    ("O'Clery et al. 2021, Eco Space density", "RCA < 0.05, then RCA > 0.25", 6, np.nan, 0.736, np.nan, np.nan),
    ("O'Clery et al. 2021, density + fixed effects", "RCA < 0.05, then RCA > 0.25", 6, np.nan, 0.83, np.nan, np.nan),
]


def table_literature(ctx: ReportContext) -> object:
    """Our test results next to published out-of-sample results for new exports."""
    rows = _chapter_rows(ctx.task1.metrics_by_year, ctx, ctx.test_years)
    ours = ("This project, final ensemble", "RCA < 0.5 for 3 years, then RCA ≥ 2 for 2 years and ≥ $1m",
            ctx.config.horizon_years, rows["base_rate"].mean(), rows["global_auc"].mean(),
            rows["best_f1_any_threshold"].mean(), rows["best_f1_precision"].mean())
    table = pd.DataFrame(PUBLISHED_RESULTS + [ours], columns=["work", "new_export", "years_ahead", "base_rate", "auc",
                                                             "best_f1", "precision_at_best_f1"])
    table["lift"] = table["precision_at_best_f1"] / table["base_rate"]
    return styled_table(
        table, formats={"years_ahead": "{:.0f}", "base_rate": "{:.2%}", "auc": "{:.3f}", "best_f1": "{:.3f}",
                        "precision_at_best_f1": "{:.1%}", "lift": "{:.0f}×"},
        column_labels={"work": "Work", "new_export": "What counts as a new export", "years_ahead": "Years ahead",
                       "base_rate": "Base rate", "auc": "AUC", "best_f1": "Best F1", "precision_at_best_f1": "Precision there",
                       "lift": "Precision ÷ base rate"},
        highlight_column="work", highlight_values=["This project, final ensemble"],
        caption="Out-of-sample results for new exports. Published values as reported; best F1 uses the cutoff that is best "
                "on the test year itself, in every row. Definitions differ, so compare lifts more than levels.",
    )


def chart_literature_auc(ctx: ReportContext) -> go.Figure:
    """AUC of published new-export models next to ours (test years); definitions differ, so this is indicative."""
    rows = _chapter_rows(ctx.task1.metrics_by_year, ctx, ctx.test_years)
    works = [(work, auc) for work, _, _, _, auc, _, _ in PUBLISHED_RESULTS] + [("This project, final ensemble", rows["global_auc"].mean())]
    table = pd.DataFrame(works, columns=["work", "auc"]).sort_values("auc")
    colors = [NAVY if work.startswith("This project") else GREY for work in table["work"]]
    figure = _horizontal_bars(table["work"], table["auc"], [f"{value:.2f}" for value in table["auc"]], colors, "AUC",
                              "%{y}: AUC %{x:.3f}<extra></extra>")
    figure.update_layout(xaxis=dict(range=[0.5, 0.9], showticklabels=True, showgrid=True, dtick=0.1), height=360)
    figure.add_vline(x=0.5, line=dict(color=INK_SECONDARY, width=1))
    ours = table.iloc[-1]["auc"] if table.iloc[-1]["work"].startswith("This project") else rows["global_auc"].mean()
    best_published = max(auc for _, _, _, _, auc, _, _ in PUBLISHED_RESULTS)
    verdict = ("is above every published model" if ours > best_published + 0.005
               else "matches the best published model" if ours >= best_published - 0.005 else "comes close to the best published model")
    return finish(figure, f"On AUC our model ({ours:.2f}) {verdict} for new exports (best published: {best_published:.2f})",
                  "out-of-sample AUC as reported (0.5 = random) · the studies define a new export differently and look "
                  "5-6 years ahead, so read this as a rough benchmark", legend=False)


def chart_link_model_quality(ctx: ReportContext) -> go.Figure:
    """Section 2: each link model's average precision divided by random guessing, averaged over the five products."""
    from main import lift_over_random_table

    lift = lift_over_random_table(ctx.task3, ctx.task3_names, ctx.config.top_k)
    lift = lift[lift["model"] != "rank_ensemble_previous_rule"]
    table = lift.groupby(["model", "model_name"], as_index=False)["average_precision_lift"].mean()
    stateless = set(ctx.task3.metrics_by_year.loc[ctx.task3.metrics_by_year["update_policy"] == "stateless", "model"])
    table = table.sort_values("average_precision_lift").tail(12)
    colors = [NAVY if model == FINAL_MODEL else (GREY if model in stateless else BLUE) for model in table["model"]]
    figure = _horizontal_bars(table["model_name"], table["average_precision_lift"],
                              [f"{value:.0f}×" for value in table["average_precision_lift"]], colors,
                              "average precision per exporter ÷ random ranking", "%{y}: %{x:.1f}× random<extra></extra>")
    learned_lifts = table[~table["model"].isin(stateless)]["average_precision_lift"]
    best_single = table[table["model"].isin(stateless)]["average_precision_lift"].max()
    return finish(figure, f"For new links the learned models rank {learned_lifts.min():.0f}-{learned_lifts.max():.0f}× "
                          f"better than random; the best single signal {best_single:.0f}×",
                  f"test forecasts checked {min(ctx.test_years)}-{max(ctx.test_years)}, average over the five products · "
                  "navy: final model · blue: learned models · grey: single signals", legend=False)


def chart_predicted_vs_actual_exports(ctx: ReportContext, years: Sequence[int]) -> go.Figure:
    """Left: how many new exports appeared vs how many we named. Right: correct names vs random lists."""
    yearly = section1_outcomes(ctx, years).groupby("label_year").sum(numeric_only=True)
    return _predicted_vs_actual(yearly.index, yearly["new_exports"], yearly["predictions"], yearly["predicted_correctly"],
                                yearly["expected_by_chance"], event="new exports")


def _predicted_vs_actual(years, happened, predictions, correct, chance, event: str) -> go.Figure:
    """Two panels per check year: how many `event` appeared vs how many we predicted; how many we got right vs chance."""
    years = np.asarray(years)
    figure = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                           subplot_titles=[f"How many: {event} that appeared vs our predictions",
                                           "How many we got right vs random lists of the same length"])
    figure.add_trace(go.Bar(x=years, y=happened, name=f"{event.capitalize()} that appeared", marker=dict(color=LIGHT_GREY),
                            hovertemplate="%{x}: %{y:,} appeared<extra></extra>"), row=1, col=1)
    figure.add_trace(go.Bar(x=years, y=predictions, name="Our predictions", marker=dict(color=BLUE),
                            hovertemplate="%{x}: %{y:,} predictions<extra></extra>"), row=1, col=1)
    figure.add_trace(go.Bar(x=years, y=correct, name="Correct predictions", marker=dict(color=NAVY),
                            hovertemplate="%{x}: %{y:,} correct<extra></extra>"), row=1, col=2)
    figure.add_trace(go.Bar(x=years, y=chance, name="Random lists (expected)", marker=dict(color=GREY),
                            hovertemplate="%{x}: %{y:.1f} expected by chance<extra></extra>"), row=1, col=2)
    figure.update_layout(barmode="group", bargap=0.28, bargroupgap=0.06, height=480)
    figure.update_xaxes(dtick=1, showgrid=False)
    figure.update_yaxes(rangemode="tozero")
    _left_align_subplot_titles(figure)
    total_correct, total_happened = float(np.sum(correct)), float(np.sum(happened))
    lift = total_correct / max(float(np.sum(chance)), 1e-9)
    return finish(figure, f"We named {total_correct:,.0f} of the {event} of {years.min()}-{years.max()} correctly, "
                          f"{lift:.0f}× what random lists would find",
                  f"{total_happened:,.0f} appeared; we made {float(np.sum(predictions)):,.0f} predictions "
                  f"({float(np.sum(predictions)) / max(total_happened, 1):.1f} per new one, a recall-first choice)",
                  height=500, legend_lift=30)


# ----- product space -----


_LAYOUTS: dict[tuple[int, float], tuple[pd.DataFrame, np.ndarray]] = {}


def _product_space(ctx: ReportContext, reference_year: int, spacing: float) -> tuple[pd.DataFrame, np.ndarray]:
    """Product-space layout, computed once per reference year and spacing."""
    key = (reference_year, spacing)
    if key not in _LAYOUTS:
        layout, edges = network_plots.compute_product_space_layout(ctx.panel, reference_year=reference_year, spacing=spacing)
        # Turn the network so its longest direction runs left to right (fills a wide page)
        coordinates = layout[["x", "y"]].to_numpy() - layout[["x", "y"]].to_numpy().mean(axis=0)
        _, _, directions = np.linalg.svd(coordinates, full_matrices=False)
        rotated = coordinates @ directions.T
        _LAYOUTS[key] = (layout.assign(x=rotated[:, 0], y=rotated[:, 1]), edges)
    return _LAYOUTS[key]


def _sector_label_positions(nodes: pd.DataFrame, span: float, minimum_products: int = 40) -> list[tuple[str, float, float]]:
    """One label per large sector, on the product with the densest same-sector neighbourhood (the cluster's core);
    a label too close to one already placed is skipped."""
    placed: list[tuple[str, float, float]] = []
    for sector, sector_nodes in sorted(nodes.groupby("sector"), key=lambda item: -len(item[1])):
        if len(sector_nodes) < minimum_products or sector in ("Services", "Other"):
            continue
        points = sector_nodes[["x", "y"]].to_numpy()
        distances = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=-1))
        crowding = np.sort(distances, axis=1)[:, 1:11].mean(axis=1)
        core_x, core_y = points[int(np.argmin(crowding))]
        if all(np.hypot(core_x - x, core_y - y) > 0.12 * span for _, x, y in placed):
            placed.append((sector, float(core_x), float(core_y)))
    return placed


def gallery_forecasts(ctx: ReportContext, minimum_new_exports: int = 6, count: int = 4) -> pd.DataFrame:
    """The best forecasts (most correct, then highest recall and precision) among country-years with at least
    `minimum_new_exports` new exports, one per country; ties broken by country code, so the choice is stable."""
    forecasts = _chapter_rows(ctx.task1.forecasts, ctx, ctx.all_years)
    happened, predicted = _as_bool(forecasts["happened"]), _as_bool(forecasts["predicted"])
    summary = forecasts.assign(happened=happened, predicted=predicted, correct=happened & predicted).groupby(
        ["row_code", "label_year"], as_index=False).agg(new_exports=("happened", "sum"), predictions=("predicted", "sum"),
                                                         correct=("correct", "sum"))
    summary = summary[summary["new_exports"] >= minimum_new_exports]
    summary["recall"] = summary["correct"] / summary["new_exports"]
    summary["precision"] = summary["correct"] / summary["predictions"].clip(lower=1)
    summary = summary.sort_values(["correct", "recall", "precision", "row_code", "label_year"],
                                  ascending=[False, False, False, True, True])
    return summary.drop_duplicates("row_code").head(count).reset_index(drop=True)


def _spread_overlapping(points: pd.DataFrame, span: float, radius_share: float = 0.018) -> pd.DataFrame:
    """Markers closer than ~1% of the plot apart are moved onto a small ring around their centre (display only)."""
    points = points.copy()
    threshold, radius = 0.012 * span, radius_share * span
    unassigned = list(points.index)
    while unassigned:
        anchor = unassigned.pop(0)
        distances = np.hypot(points.loc[unassigned, "x"] - points.loc[anchor, "x"], points.loc[unassigned, "y"] - points.loc[anchor, "y"])
        group = [anchor] + [index for index, distance in zip(unassigned, distances) if distance < threshold]
        unassigned = [index for index in unassigned if index not in group]
        if len(group) > 1:
            centre_x, centre_y = points.loc[group, "x"].mean(), points.loc[group, "y"].mean()
            for position, index in enumerate(group):
                angle = 2 * np.pi * position / len(group) + np.pi / 2
                points.loc[index, ["x", "y"]] = [centre_x + radius * np.cos(angle), centre_y + radius * np.sin(angle)]
    return points


def product_space_figure(ctx: ReportContext, country_code: str, label_year: int, layout: pd.DataFrame,
                         edges: np.ndarray, title: str, subtitle: str) -> go.Figure:
    """The product space with one country's exports, its predictions and what happened (overlaps spread out)."""
    products = ctx.product_metadata.set_index("product_code")
    nodes = layout.assign(product_name=layout["product_code"].map(products["product_name"]).fillna(layout["product_code"]),
                          sector=layout["product_code"].map(products["sector"]).fillna("Other"))
    by_code = nodes.set_index("product_code")
    span = max(nodes["x"].max() - nodes["x"].min(), nodes["y"].max() - nodes["y"].min())
    figure = go.Figure()
    edge_x, edge_y = network_plots._line_coordinates(nodes["x"].to_numpy()[edges[:, 0]], nodes["y"].to_numpy()[edges[:, 0]],
                                                     nodes["x"].to_numpy()[edges[:, 1]], nodes["y"].to_numpy()[edges[:, 1]])
    figure.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(color="#ededed", width=0.8),
                                hoverinfo="skip", showlegend=False))
    figure.add_trace(go.Scatter(x=nodes["x"], y=nodes["y"], mode="markers", name="Other products",
                                marker=dict(color="#d4d4d4", size=6), text=nodes["product_name"] + " (" + nodes["sector"] + ")",
                                hovertemplate="%{text}<extra></extra>"))

    origin = label_year - ctx.config.horizon_years
    country_index = list(ctx.panel.country_codes).index(country_code)
    exported = ctx.panel.product_codes[ctx.panel.up_to(origin).exports_competitively(origin)[country_index]]
    exported_nodes = by_code.loc[by_code.index.intersection(list(exported))]
    figure.add_trace(go.Scatter(x=exported_nodes["x"], y=exported_nodes["y"], mode="markers",
                                name=f"Exported competitively in {origin}", marker=dict(color="#7d7d7d", size=7),
                                text=exported_nodes["product_name"], hovertemplate="%{text}: exported already<extra></extra>"))

    forecasts = ctx.task1.forecasts
    rows = _chapter_rows(forecasts[(forecasts["row_code"] == country_code)], ctx, [label_year])
    happened, predicted = _as_bool(rows["happened"]), _as_bool(rows["predicted"])
    outcome = np.select([predicted & happened, predicted & ~happened, ~predicted & happened],
                        ["Predicted and happened", "Predicted, did not happen", "Happened, not predicted"], default="")
    marked = rows.assign(outcome=outcome)[outcome != ""]
    marked = marked[marked["column_code"].isin(by_code.index)]
    points = by_code.loc[marked["column_code"], ["x", "y", "product_name"]].reset_index().assign(outcome=marked["outcome"].to_numpy())
    points = _spread_overlapping(points, span)
    styles = {"Predicted and happened": (NAVY, "star", 17), "Predicted, did not happen": (ORANGE, "circle", 11),
              "Happened, not predicted": (GREEN, "diamond", 12)}
    for name, (color, symbol, size) in styles.items():
        group = points[points["outcome"] == name]
        figure.add_trace(go.Scatter(x=group["x"], y=group["y"], mode="markers", name=f"{name} ({len(group)})",
                                    marker=dict(color=color, symbol=symbol, size=size, line=dict(width=1.5, color=SURFACE)),
                                    text=group["product_name"], hovertemplate=f"%{{text}}<br>{name}<extra></extra>"))

    # Sector names where most of the sector's products sit, so the clusters can be read
    for sector, x, y in _sector_label_positions(nodes, span):
        figure.add_annotation(x=x, y=y, text=sector, showarrow=False, yshift=14,
                              font=dict(size=12, color="#6f6f6f"), bgcolor="rgba(255,255,255,0.8)")
    figure.update_layout(xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"), height=520,
                         plot_bgcolor=SURFACE)
    return finish(figure, title, subtitle, legend=True, source_offset=8)


def show_product_space_gallery(ctx: ReportContext, minimum_new_exports: int = 6, count: int = 4) -> None:
    """The best country forecasts (with at least `minimum_new_exports` new exports), each drawn in the product space."""
    reference_year = min(ctx.test_years) - ctx.config.horizon_years
    layout, edges = _product_space(ctx, reference_year, 1.3)
    chosen = gallery_forecasts(ctx, minimum_new_exports, count)
    products = ctx.product_metadata.set_index("product_code")["product_name"]
    for row in chosen.itertuples():
        origin = row.label_year - ctx.config.horizon_years
        display(product_space_figure(
            ctx, row.row_code, row.label_year, layout, edges,
            f"{ctx.name(row.row_code)}: {row.correct} of its {row.new_exports} new exports named correctly, "
            f"{row.predictions} predictions",
            f"forecast made in {origin}, checked in {row.label_year} · each dot is a product; products sit close when "
            "countries tend to export both · grey labels: sectors", ))
        forecasts = _chapter_rows(ctx.task1.forecasts[ctx.task1.forecasts["row_code"] == row.row_code], ctx, [row.label_year])
        predicted = forecasts[_as_bool(forecasts["predicted"])].sort_values("rank_within_row")
        missed = forecasts[_as_bool(forecasts["happened"]) & ~_as_bool(forecasts["predicted"])].sort_values("rank_within_row")
        predicted_text = ", ".join(("**" + products.get(code, code) + " ✓**") if hit else products.get(code, code)
                                   for code, hit in zip(predicted["column_code"], _as_bool(predicted["happened"])))
        missed_text = ", ".join(f"{products.get(code, code)} (rank {rank:.0f})"
                                for code, rank in zip(missed["column_code"], missed["rank_within_row"]))
        say(f"*Predicted, in order:* {predicted_text}.  \n*Appeared but not predicted:* {missed_text}.")


LARGE_ECONOMIES = ("USA", "CHN")


def large_economy_summary(ctx: ReportContext, label_years: Sequence[int] = (2019, 2024)) -> pd.DataFrame:
    """Per large economy: share of world exports at each forecast date, what RCA >= 2 then demands, and the
    predictions and new exports of the final model over all check years."""
    forecasts = _chapter_rows(ctx.task1.forecasts[ctx.task1.forecasts["row_code"].isin(LARGE_ECONOMIES)], ctx, ctx.all_years)
    happened, predicted = _as_bool(forecasts["happened"]), _as_bool(forecasts["predicted"])
    totals = forecasts.assign(happened=happened, predicted=predicted).groupby("row_code")[["happened", "predicted"]].sum()
    panel_years = list(ctx.panel.years)
    rows = []
    for country_code in LARGE_ECONOMIES:
        country_index = list(ctx.panel.country_codes).index(country_code)
        row = {"country_code": country_code, "country": ctx.name(country_code)}
        for label_year in label_years:
            origin = label_year - ctx.config.horizon_years
            exports_in_origin = ctx.panel.export_values[panel_years.index(origin)]
            # RCA >= 2  <=>  the country's share of world trade in the product >= 2 x its share of all world exports
            row[f"world_share_{origin}"] = exports_in_origin[country_index].sum() / exports_in_origin.sum()
        row["predictions"] = int(totals.loc[country_code, "predicted"]) if country_code in totals.index else 0
        row["new_exports"] = int(totals.loc[country_code, "happened"]) if country_code in totals.index else 0
        rows.append(row)
    return pd.DataFrame(rows)


def _show_country_forecasts(ctx: ReportContext, country_code: str, label_years: Sequence[int], layout: pd.DataFrame,
                            edges: np.ndarray) -> None:
    """One country's forecast in the product space for each check year (final model as it was used)."""
    forecasts = _chapter_rows(ctx.task1.forecasts[ctx.task1.forecasts["row_code"] == country_code], ctx, label_years)
    for label_year in label_years:
        origin = label_year - ctx.config.horizon_years
        rows = forecasts[forecasts["label_year"] == label_year]
        happened, predicted = _as_bool(rows["happened"]), _as_bool(rows["predicted"])
        predictions, new_exports, correct = int(predicted.sum()), int(happened.sum()), int((happened & predicted).sum())
        model = "frozen model" if label_year in ctx.test_years else "model retrained every year"
        outcome = (f"{correct} of {predictions} prediction{'' if predictions == 1 else 's'} came true" if predictions
                   else "no predictions")
        display(product_space_figure(
            ctx, country_code, label_year, layout, edges,
            f"{ctx.name(country_code)}: {outcome}, {new_exports} new export{'' if new_exports == 1 else 's'}",
            f"forecast made in {origin} ({model}), checked in {label_year} · dark grey: exported competitively in "
            f"{origin}"))


def show_large_economies(ctx: ReportContext, label_years: Sequence[int] = (2019, 2024)) -> None:
    """The United States and China in the product space for both forecast periods, for contrast with the gallery."""
    reference_year = min(ctx.test_years) - ctx.config.horizon_years
    layout, edges = _product_space(ctx, reference_year, 1.3)
    for country_code in LARGE_ECONOMIES:
        _show_country_forecasts(ctx, country_code, label_years, layout, edges)
    summary = large_economy_summary(ctx, label_years)
    origins = [label_year - ctx.config.horizon_years for label_year in label_years]
    lines = ["| | " + " | ".join(f"Share of world exports, {origin}" for origin in origins)
             + f" | RCA ≥ 2 in {origins[-1]} needs a world market share of at least"
             f" | Predictions {ctx.all_years[0]}-{ctx.all_years[-1]}"
             f" | New exports {ctx.all_years[0]}-{ctx.all_years[-1]} |",
             "|---|" + "---:|" * (len(origins) + 3)]
    for row in summary.itertuples():
        shares = [getattr(row, f"world_share_{origin}") for origin in origins]
        lines.append(f"| {row.country} | " + " | ".join(f"{share:.0%}" for share in shares)
                     + f" | {2 * shares[-1]:.0%} | {row.predictions} | {row.new_exports} |")
    say("\n".join(lines))


def export_growth_sources(ctx: ReportContext, country_code: str, first_year: int, last_year: int,
                          candidate_rca: float = 0.5, top: int = 5) -> dict:
    """How much of a country's export growth came from products it already exported (RCA >= `candidate_rca`)
    in `first_year`. Those products can never count as new exports, whatever happens to them later."""
    years = list(ctx.panel.years)
    country_index = list(ctx.panel.country_codes).index(country_code)
    start = ctx.panel.export_values[years.index(first_year), country_index]
    end = ctx.panel.export_values[years.index(last_year), country_index]
    start_rca = ctx.panel.rca[years.index(first_year), country_index]
    growth = end - start
    names = ctx.product_metadata.set_index("product_code")["product_name"]
    biggest = np.argsort(-growth)[:top]
    return {
        "first_year": first_year, "last_year": last_year, "start": float(start.sum()), "end": float(end.sum()),
        "share_from_exported": float(growth[start_rca >= candidate_rca].sum() / growth.sum()),
        "biggest": [(names.get(ctx.panel.product_codes[k], ctx.panel.product_codes[k]), float(growth[k]),
                     float(start_rca[k])) for k in biggest],
    }


def country_forecast_totals(ctx: ReportContext, country_code: str) -> dict:
    """Predictions, correct predictions and new exports of the final model over all check years."""
    rows = _chapter_rows(ctx.task1.forecasts[ctx.task1.forecasts["row_code"] == country_code], ctx, ctx.all_years)
    happened, predicted = _as_bool(rows["happened"]), _as_bool(rows["predicted"])
    return {"predictions": int(predicted.sum()), "correct": int((happened & predicted).sum()),
            "new_exports": int(happened.sum())}


def show_vietnam(ctx: ReportContext, label_years: Sequence[int] = (2019, 2024)) -> None:
    """Vietnam for both forecast periods, and where its export growth came from."""
    reference_year = min(ctx.test_years) - ctx.config.horizon_years
    layout, edges = _product_space(ctx, reference_year, 1.3)
    _show_country_forecasts(ctx, "VNM", label_years, layout, edges)
    first_origin = min(label_years) - ctx.config.horizon_years
    growth = export_growth_sources(ctx, "VNM", first_origin, int(ctx.panel.years[-1]))
    totals = country_forecast_totals(ctx, "VNM")
    parts = [f"{name.lower()} (+${value / 1e9:.0f} billion, RCA {rca:.1f} in {growth['first_year']})"
             for name, value, rca in growth["biggest"][:3]]
    biggest = ", ".join(parts[:-1]) + " and " + parts[-1]
    say(f"Vietnam's exports grew from ${growth['start'] / 1e9:.0f} billion in {growth['first_year']} to "
        f"${growth['end'] / 1e9:.0f} billion in {growth['last_year']}, {growth['end'] / growth['start']:.1f} times as much. "
        f"{growth['share_from_exported']:.0%} of that growth came from products it already exported with an RCA of at "
        f"least 0.5 in {growth['first_year']}, led by {biggest}. In {ctx.all_years[0]}-{ctx.all_years[-1]} Vietnam added "
        f"{totals['new_exports']} new exports by our definition, and {totals['correct']} of our {totals['predictions']} "
        "predictions for it came true.")


# ----- Chapter 1 and 2: new trade links -----


def chart_link_lift(ctx: ReportContext, years: Sequence[int]) -> go.Figure:
    """Per product: share of our link predictions that came true vs the share of all candidates (log scale)."""
    table = link_yearly(ctx, years).groupby(["product_group", "product"], as_index=False).sum(numeric_only=True)
    table["precision"] = table["threshold_hits"] / table["threshold_predictions"].clip(lower=1)
    table["base"] = table["positives"] / table["candidates"]
    table["lift"] = table["precision"] / table["base"]
    table = table.sort_values("lift")
    figure = go.Figure()
    for row in table.itertuples():
        figure.add_trace(go.Scatter(x=[row.base * 100, row.precision * 100], y=[row.product, row.product], mode="lines",
                                    line=dict(color=LIGHT_GREY, width=6), showlegend=False, hoverinfo="skip"))
    figure.add_trace(go.Scatter(x=table["base"] * 100, y=table["product"], mode="markers", name="All candidates (random guess)",
                                marker=dict(color=GREY, size=13), hovertemplate="%{y}: %{x:.2f}% of candidates became links<extra></extra>"))
    figure.add_trace(go.Scatter(x=table["precision"] * 100, y=table["product"], mode="markers+text", name="Our predictions",
                                marker=dict(color=NAVY, size=15), text=[f"  {lift:.0f}×" for lift in table["lift"]],
                                textposition="middle right", textfont=dict(color=NAVY, size=13),
                                customdata=np.column_stack([table["threshold_hits"], table["threshold_predictions"]]),
                                hovertemplate="%{y}: %{customdata[0]:.0f} of %{customdata[1]:.0f} predictions came true "
                                              "(%{x:.1f}%)<extra></extra>"))
    figure.update_layout(xaxis=dict(type="log", title="share that became a lasting new link (%, log scale)",
                                    tickvals=[0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50],
                                    ticktext=["0.05", "0.1", "0.2", "0.5", "1", "2", "5", "10", "20", "50"]),
                         yaxis=dict(title=None, showgrid=False), height=420, margin_r=80)
    return finish(figure, f"For every product our link predictions come true {table['lift'].min():.0f}-"
                          f"{table['lift'].max():.0f}× more often than a random pick",
                  f"check years {min(years)}-{max(years)} · grey: share of all candidate pairs that became a lasting link · "
                  "navy: share of our predictions that did · label: ratio")


def show_link_maps(ctx: ReportContext, check_year: int) -> None:
    """One world map per product: existing links at the forecast date, our predictions and the links that formed."""
    origin = check_year - ctx.config.horizon_years
    policy = "frozen" if check_year in ctx.test_years else ctx.headline_policy
    forecasts = ctx.task3.forecasts
    for group, label in PRODUCT_LABELS.items():
        rows = forecasts[(forecasts["product_group"] == group) & (forecasts["model"] == FINAL_MODEL)
                         & (forecasts["update_policy"] == policy) & (forecasts["label_year"] == check_year)]
        view = ctx.link_panels[group].up_to(origin)
        existing = np.where(view.exports_competitively(origin), view.export_values(origin), 0.0)
        hits = int((_as_bool(rows["happened"]) & _as_bool(rows["predicted"])).sum())
        figure = network_plots.plot_trade_network_map(existing, ctx.link_country_codes, ctx.country_metadata, rows, "",
                                                      link_floor_usd=ctx.link_panels[group].link_floor_usd)
        finish(figure, f"{label}: {hits} of {int(_as_bool(rows['predicted']).sum())} predicted new links had formed "
                       f"by {check_year}",
               f"forecast made in {origin} with data up to {origin} · grey lines: the largest existing links · "
               "dot size: the country's trade in the product", height=600, legend=False, source_offset=6)
        figure.update_layout(showlegend=True, legend=dict(orientation="v", x=0.01, xanchor="left", y=0.02, yanchor="bottom",
                                                          bgcolor="rgba(255,255,255,0.85)"))
        display(figure)


def chart_links_by_year(ctx: ReportContext) -> go.Figure:
    """Small multiples, one per product: new links per check year and how many of them we named."""
    table = link_yearly(ctx)
    products = list(PRODUCT_LABELS)
    figure = make_subplots(rows=1, cols=len(products), shared_yaxes=True, horizontal_spacing=0.025,
                           subplot_titles=[PRODUCT_LABELS[group] for group in products])
    for position, group in enumerate(products, start=1):
        rows = table[table["product_group"] == group]
        figure.add_trace(go.Bar(x=rows["label_year"], y=rows["positives"], marker=dict(color=LIGHT_GREY), width=0.8,
                                name="New links that formed", showlegend=position == 1,
                                customdata=rows["threshold_predictions"],
                                hovertemplate="%{x}: %{y} new links · %{customdata} predictions<extra></extra>"),
                         row=1, col=position)
        figure.add_trace(go.Bar(x=rows["label_year"], y=rows["threshold_hits"], marker=dict(color=NAVY), width=0.5,
                                name="Named correctly by us", showlegend=position == 1,
                                hovertemplate="%{x}: %{y} named correctly<extra></extra>"), row=1, col=position)
        figure.add_trace(go.Scatter(x=rows["label_year"], y=rows["expected_by_chance"], mode="markers",
                                    marker=dict(symbol="line-ew", size=14, line=dict(width=2.5, color=ORANGE)),
                                    name="Random lists of the same length", showlegend=position == 1,
                                    hovertemplate="%{x}: %{y:.1f} expected by chance<extra></extra>"), row=1, col=position)
        figure.add_vrect(x0=ctx.walk_forward_years[0] - 0.5, x1=ctx.walk_forward_years[-1] + 0.5, fillcolor="#f2f5fa",
                         line_width=0, layer="below", row=1, col=position)
    figure.update_layout(barmode="overlay", height=470)
    figure.update_xaxes(tickvals=[ctx.all_years[0], ctx.walk_forward_years[0], ctx.all_years[-1]], showgrid=False,
                        tickfont=dict(size=11))
    for annotation in figure.layout.annotations:
        annotation.update(font=dict(size=13, color=INK_PRIMARY))
    totals = table.sum(numeric_only=True)
    return finish(figure, f"Year after year we name about {totals['threshold_hits'] / len(ctx.all_years):.0f} of the "
                          f"~{totals['positives'] / len(ctx.all_years):.0f} new links per year in the five products, "
                          f"{totals['threshold_hits'] / max(totals['expected_by_chance'], 1e-9):.0f}× random",
                  f"check years {ctx.all_years[0]}-{ctx.all_years[-1]} · shaded: Chapter 2, model retrained every year · "
                  "each forecast made three years earlier", height=490, legend_lift=30)


def chart_supplier_shares(ctx: ReportContext) -> go.Figure:
    """Europe's crude-oil suppliers: the 2022 shift that every forecast made before it had to miss."""
    europe = set(ctx.country_metadata.loc[ctx.country_metadata["region"] == "Europe", "country_code"]) - {"RUS", "BLR"}
    flows = ctx.product_group_flows[ctx.product_group_flows["product_group"] == "crude_oil"]
    flows = flows[flows["importer_code"].isin(europe) & ~flows["exporter_code"].isin(europe)]
    totals = flows.groupby(["year", "exporter_code"])["export_value"].sum().unstack(fill_value=0.0)
    shares = totals.div(totals.sum(axis=1), axis=0) * 100
    last_year = int(shares.index.max())
    leaders = list(dict.fromkeys(shares.loc[last_year].nlargest(5).index.tolist() + ["RUS"]))
    top_new = next(code for code in leaders if code != "RUS")
    figure = go.Figure()
    for code in leaders:
        color = ORANGE if code == "RUS" else (NAVY if code == top_new else GREY)
        figure.add_trace(go.Scatter(x=shares.index, y=shares[code], mode="lines", line=dict(color=color, width=3 if color != GREY else 1.5),
                                    name=ctx.name(code), showlegend=False,
                                    hovertemplate=f"{ctx.name(code)}<br>%{{x}}: %{{y:.1f}}%<extra></extra>"))
        if color != GREY:
            figure.add_annotation(x=last_year, y=shares.loc[last_year, code], xanchor="left", xshift=6, showarrow=False,
                                  text=f"<b>{ctx.name(code)}</b>", font=dict(size=12, color=color))
    figure.add_vline(x=2022, line=dict(color=INK_SECONDARY, width=1, dash="dot"))
    figure.add_annotation(x=2022, y=1.0, yref="paper", yanchor="bottom", text="2022: war and sanctions", showarrow=False,
                          font=dict(size=11, color=INK_SECONDARY))
    figure.update_layout(xaxis=dict(dtick=2, showgrid=False, range=[shares.index.min() - 0.5, last_year + 0.5]),
                         yaxis=dict(title="share of imports (%)", rangemode="tozero"))
    finish(figure, f"Europe replaced Russian crude oil within two years: {shares.loc[2021, 'RUS']:.0f}% of imports in 2021, "
                   f"{shares.loc[last_year, 'RUS']:.0f}% in {last_year}",
           f"share of Europe's crude-oil imports by supplier · trade between European countries left out · grey: the other "
           f"large suppliers of {last_year}", SOURCE_TRADE, height=460, legend=False)
    figure.update_layout(margin_r=140)
    return figure


# ----- Chapter 2: walk-forward -----


def chart_outcomes_by_year(ctx: ReportContext) -> go.Figure:
    """Every new export of every check year: guessed, in the country's top 50, or ranked lower."""
    outcomes = section1_outcomes(ctx)
    yearly = outcomes.groupby("label_year")[["new_exports", "predicted_correctly", "ranked_high_not_predicted",
                                              "ranked_lower", "predictions", "expected_by_chance"]].sum()
    totals = yearly.sum()
    figure = plotting.plot_new_export_outcomes_by_year(yearly, "", None, ranked_high_within=50,
                                                      horizon_years=ctx.config.horizon_years)
    _shade_walk_forward(figure, ctx)
    figure.update_layout(yaxis=dict(showgrid=True), xaxis=dict(title=None))
    return finish(figure, f"Each year we name about {totals['predicted_correctly'] / len(yearly):.0f} of ~"
                          f"{totals['new_exports'] / len(yearly):.0f} new exports, and rank another "
                          f"{totals['ranked_high_not_predicted'] / len(yearly):.0f} in the country's top 50",
                  f"all {ctx.panel.country_count} countries · new strong exports per check year, forecast three years "
                  f"earlier · {totals['predictions'] / len(yearly):,.0f} predictions a year; random lists would have "
                  f"named {totals['expected_by_chance'] / len(yearly):.1f} a year", height=500, legend_lift=24)


def chart_share_map(ctx: ReportContext) -> go.Figure:
    """Map: share of each country's new exports (all check years) that we named correctly."""
    outcomes = section1_outcomes(ctx)
    columns = ["new_exports", "predicted_correctly", "ranked_high_not_predicted", "predictions", "expected_by_chance"]
    table = (outcomes.groupby("row_code")[columns].sum().query("new_exports > 0").reset_index()
             .rename(columns={"row_code": "country_code"}))
    table["percent"] = 100 * table["predicted_correctly"] / table["new_exports"]
    names = table["country_code"].map(ctx.country_names).fillna(table["country_code"])
    hover = ("<b>" + names + "</b><br>" + table["predicted_correctly"].map("{:,.0f}".format) + " of "
             + table["new_exports"].map("{:,.0f}".format) + " new exports named correctly ("
             + table["percent"].map("{:.0f}%".format) + ")<br>" + table["ranked_high_not_predicted"].map("{:,.0f}".format)
             + " more in its top 50 · " + table["predictions"].map("{:,.0f}".format) + " predictions")
    with_hit = table["predicted_correctly"] > 0
    figure = plotting.plot_country_metric_map(table, "percent", "", color_title="Named", hover_texts=hover,
                                              value_range=(0, 40), value_suffix="%")
    return finish(figure, f"{with_hit.sum()} of {len(table)} countries got at least one correct prediction; together "
                          f"they had {table.loc[with_hit, 'new_exports'].sum() / table['new_exports'].sum():.0%} of all new exports",
                  f"share of each country's new exports of {ctx.all_years[0]}-{ctx.all_years[-1]} that we named three "
                  "years ahead · grey: no new export · colours capped at 40%", height=560, legend=False, source_offset=4)


def chart_learning_each_year(ctx: ReportContext) -> go.Figure:
    """Ranking quality per check year: frozen model vs retrained every year vs warm-started, with random guessing."""
    metrics = ctx.task1.metrics_by_year[ctx.task1.metrics_by_year["model"] == FINAL_MODEL]
    random_ap = random_guessing_reference(ctx.task1.metrics_by_row, ctx.config.top_k).set_index("label_year")
    figure = go.Figure()
    _shade_walk_forward(figure, ctx)
    styles = {"frozen": ("Trained once (2014), never updated", GREY, "dot"),
              "refit": ("Retrained every year (used in Chapter 2)", NAVY, "solid"),
              "adaptive": ("Updated every year, recent years weighted more", BLUE, "dash")}
    for policy, (label, color, dash) in styles.items():
        rows = metrics[metrics["update_policy"] == policy].sort_values("label_year")
        figure.add_trace(go.Scatter(x=rows["label_year"], y=rows["mean_row_average_precision"], mode="lines+markers",
                                    name=label, line=dict(color=color, width=3, dash=dash), marker=dict(size=7, color=color),
                                    hovertemplate=f"{label}<br>%{{x}}: %{{y:.3f}}<extra></extra>"))
    years = sorted(metrics["label_year"].unique())
    figure.add_trace(go.Scatter(x=years, y=random_ap.loc[years, "random_mean_row_average_precision"], mode="lines",
                                name="Random guessing", line=dict(color=INK_SECONDARY, width=1.5, dash="dot"),
                                hovertemplate="random<br>%{x}: %{y:.3f}<extra></extra>"))
    figure.update_layout(xaxis=dict(dtick=1, showgrid=False), yaxis=dict(title="average precision per country",
                                                                          rangemode="tozero"), height=460)
    walk = metrics[metrics["label_year"].isin(ctx.walk_forward_years)].groupby("update_policy")["mean_row_average_precision"].mean()
    gain = walk.get("refit", np.nan) / walk.get("frozen", np.nan) - 1
    title = (f"Retraining every year keeps ranking quality {gain:+.0%} above a frozen model after 2019"
             if gain > 0.02 else "Retraining every year adds little: the 2014 model still ranks about as well after 2019")
    return finish(figure, title, "final ensemble · average precision per country and check year · each forecast made "
                                 "three years before the check year", height=500, legend_lift=24)


# ----- Chapter 3: what drives the forecasts -----


OWN_HISTORY_FEATURES = {"almost_there", "rca_now", "rca_one_year_ago", "rca_two_years_ago", "log_value_now",
                        "log_value_change_two_years", "past_peak_rca", "years_since_competitive"}
RELATEDNESS_FEATURES = {"sapling_similarity", "appearance_density", "density_proximity", "density_cosine", "density_jaccard",
                        "density_change", "country_neighbors_k10", "latent_factor_affinity", "trade_partner_neighbors",
                        "geographic_neighbors"}


def _feature_family(feature: str) -> str:
    """Groups the tree features for the chart: own history, relatedness, or size and context."""
    if feature in OWN_HISTORY_FEATURES:
        return "own history"
    if feature in RELATEDNESS_FEATURES or "density" in feature or "neighbor" in feature:
        return "relatedness"
    return "size and context"


def chart_feature_importance(ctx: ReportContext, count: int = 12) -> go.Figure:
    """Share of the boosted trees' split gain per feature (Section 1), top features."""
    table = ctx.task1.gradient_boosting_importance
    table = table[table["model"] == "gradient_boosting"] if "model" in table else table
    table = table.sort_values("gain_share", ascending=False).head(count).sort_values("gain_share")
    labels = table["feature"].map(ctx.task1_names).fillna(table["feature"].str.replace("_", " ").str.capitalize())
    all_features = ctx.task1.gradient_boosting_importance
    all_features = all_features[all_features["model"] == "gradient_boosting"] if "model" in all_features else all_features
    shares = all_features.groupby(all_features["feature"].map(_feature_family))["gain_share"].sum()
    colors = [{"relatedness": NAVY, "own history": BLUE}.get(_feature_family(feature), GREY) for feature in table["feature"]]
    figure = _horizontal_bars(labels, table["gain_share"] * 100, [f"{value * 100:.1f}%" for value in table["gain_share"]],
                              colors, "share of total split gain", "%{y}: %{x:.1f}%<extra></extra>")
    return finish(figure, f"Relatedness ({shares.get('relatedness', 0):.0%}) and the product's own history "
                          f"({shares.get('own history', 0):.0%}) carry most of what the trees learn",
                  f"boosted trees, new exports · top {count} features by split gain · navy: relatedness · blue: the product's "
                  "own past in the country · grey: size and context", legend=False)


def text_external_data(ctx: ReportContext) -> None:
    """How much the ensemble with external data beats the one without, per section (all check years)."""
    def average_precision(results, model, years, column):
        rows = _chapter_rows(results.metrics_by_year, ctx, years, model)
        return rows[column].mean()

    exports_with = average_precision(ctx.task1, FINAL_MODEL, ctx.all_years, "mean_row_average_precision")
    exports_without = average_precision(ctx.task1, "rank_ensemble_trade", ctx.all_years, "mean_row_average_precision")
    links_with = average_precision(ctx.task3, FINAL_MODEL, ctx.all_years, "global_average_precision")
    links_without = average_precision(ctx.task3, "rank_ensemble_trade", ctx.all_years, "global_average_precision")
    say(f"**What the external data add.** Trade agreements, sanctions, gravity variables and uncertainty change the "
        f"average precision of the new-export ensemble by {exports_with / exports_without - 1:+.0%} and of the new-link "
        f"ensemble by {links_with / links_without - 1:+.0%} (check years {ctx.all_years[0]}-{ctx.all_years[-1]}, "
        "same models with and without these inputs). A sanction or a new trade agreement says a lot about whether two "
        "countries will start trading; it says much less about which product a country will learn to make.")


def text_weighting(ctx: ReportContext) -> None:
    """The weighting experiment: final ensemble vs the earlier weighting rule, correct predictions on all check years."""
    def correct(results, model):
        rows = _chapter_rows(results.metrics_by_year, ctx, ctx.all_years, model)
        return rows["threshold_hits"].sum()

    say(f"**A change that did not pay off.** Before testing we pulled the ensemble's searched weights halfway towards "
        f"equal weights (Section 1) and shared the weight search across the five products (Section 2), hoping for more "
        f"stable weights. On the check years the earlier rule, a plain search on the validation years, did as well or "
        f"slightly better: {correct(ctx.task1, 'rank_ensemble_previous_rule'):,.0f} vs "
        f"{correct(ctx.task1, FINAL_MODEL):,.0f} correct new exports and "
        f"{correct(ctx.task3, 'rank_ensemble_previous_rule'):,.0f} vs {correct(ctx.task3, FINAL_MODEL):,.0f} correct new "
        "links. The gap is about one prediction a year, within the noise, so we kept the rule we had fixed in advance.")
