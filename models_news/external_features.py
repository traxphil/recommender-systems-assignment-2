"""Features from the external signals: CEPII Gravity, the Global Sanctions Data Base, the World Uncertainty Index.

Section 1 (rows = countries, columns = products)
    CountryContextFeatures   uncertainty, development level, WTO membership, sanctions faced
    MarketAccessFeatures     share of world demand for the product that sits in countries the exporter has a trade
                             agreement with (or that sanction it) — the only external signal that differs per product
    TradeAgreementMarketAccess  the agreement share alone, as a single signal to compare with the others
Section 2 (rows = exporters, columns = importers)
    PairInstitutionFeatures  trade agreement, WTO, language, colonial ties, distance, size, uncertainty and sanctions
                             of the two countries
    SanctionsAndSubstitution direction-aware trade restrictions, financial and payment-system sanctions between the
                             two, and substitution pressure: an importer that has just sanctioned its suppliers needs
                             new ones, an exporter whose customers just closed their markets needs new customers
    (gravity_features.py     the flow a gravity model expects between the two countries)

Every component reads only the forecast (origin) year through the look-ahead-guarded ExternalSignalsView.
Signals that are not loaded come out as NaN columns, which the boosted trees ignore.

Sanctions: a complete ban (all imports from / all exports to a country, e.g. the US on Cuba) and a partial restriction
(some goods, e.g. dual-use exports; most trade sanctions) are separate features, because new links form under the
second but hardly under the first. A link is blocked by a ban of the importer on imports from the exporter or by a ban
of the exporter on exports to the importer.

Trade agreements: what a new agreement changes is news for a few years, then it is part of the trade history. Section 1
sums over many partner markets, so there each agreement is weighted by exp(-(years in force - 1) / 3) (half-life about
two years, the forecast horizon is three); Section 2 gives the trees the years in force of the pair's agreement directly
(any decay is a monotone transform, which a tree does not need).

Direction forcing: each component declares `monotone_directions` for the features whose direction is settled (a
complete ban can only lower the chance of a link, a trade agreement only raise it; distance, common language and colonial
ties as in the gravity literature, Head & Mayer 2014). The boosted trees with external data try their settings with and
without these LightGBM monotone constraints and keep what works best on the validation years.
"""
from __future__ import annotations

import numpy as np

from Lib.external_data import ExternalSignals
from Lib.rca_panel import RcaPanelView
from Lib.shared_types import CandidatePairs, StatelessRecommender

AGREEMENT_NEWS_DECAY_YEARS = 3.0  # Section 1: weight of an agreement = exp(-(years in force - 1) / 3)
LONG_STANDING_YEARS = 30.0  # agreements already in force in the first data year (1995) count as this old
LIFTED_LOOKBACK_YEARS = 10


def agreement_years_in_force(signals: ExternalSignals, origin_year: int) -> np.ndarray:
    """[country, country]: consecutive years the pair's trade agreement has been in force up to the origin year
    (1 = first year), 0 without one. CEPII data are loaded from 1995: agreements in force then count as long-standing."""
    view = signals.up_to(origin_year)
    first_year = signals.first_year
    years = None
    for year in range(first_year, origin_year + 1):
        in_force = np.nan_to_num(view.pair("trade_agreement", year)) > 0
        years = np.where(in_force, LONG_STANDING_YEARS, 0.0) if years is None else (years + 1.0) * in_force
    return years


def blocking_restrictions(view, year: int, kind: str) -> np.ndarray:
    """[exporter, importer]: 1 where a sanction of `kind` blocks sales from the exporter to the importer: the importer
    restricts imports from the exporter, or the exporter restricts its exports to the importer.
    kind: "complete" (complete bans), "partial" (some goods only), "any" (either), "complete_years" (years in force)."""
    names = {
        "complete": ("complete_import_ban", "complete_export_ban"),
        "partial": ("partial_import_restriction", "partial_export_restriction"),
        "any": ("import_restriction", "export_restriction"),
        "complete_years": ("complete_import_ban_years", "complete_export_ban_years"),
    }[kind]
    import_side, export_side = (np.nan_to_num(view.pair(name, year)) for name in names)
    return np.maximum(import_side.T, export_side)  # import_side is [importer (sender), exporter (target)]


def _market_shares(signals: ExternalSignals, origin_view: RcaPanelView, origin_year: int) -> dict:
    """[countries, products] shares of each product's world imports (by panel countries) in markets that are open,
    newly opened, closed or partly closed to the country; None where the source is missing."""
    view = signals.up_to(origin_year)
    imports = origin_view.import_values(origin_year)
    world_imports = imports.sum(axis=0)

    def share(weights: np.ndarray) -> np.ndarray:
        reachable_imports = np.nan_to_num(weights) @ imports
        return np.divide(reachable_imports, world_imports, out=np.zeros_like(reachable_imports), where=world_imports > 0)

    shares = dict.fromkeys(("agreement", "new_agreement", "complete_ban", "partial_restriction"))
    if view.has("trade_agreement"):
        years_in_force = agreement_years_in_force(signals, origin_year)
        shares["agreement"] = share(years_in_force > 0)
        shares["new_agreement"] = share(np.where(years_in_force > 0, np.exp(-(years_in_force - 1.0) / AGREEMENT_NEWS_DECAY_YEARS), 0.0))
    if view.has("complete_import_ban"):
        shares["complete_ban"] = share(blocking_restrictions(view, origin_year, "complete"))
        shares["partial_restriction"] = share(blocking_restrictions(view, origin_year, "partial"))
    return shares


class CountryContextFeatures:
    """Section 1: the country's situation in the forecast year (the same value for all its candidate products)."""

    SIGNALS = ("uncertainty", "uncertainty_change_3y", "trade_uncertainty", "log_gdp_per_capita", "log_population",
               "wto_member", "sanctions_faced", "trade_sanctions_faced", "financial_sanctions_faced",
               "payment_restrictions_faced")
    feature_names = [f"country_{name}" for name in SIGNALS]

    def __init__(self, signals: ExternalSignals) -> None:
        self.signals = signals

    def compute(self, candidates: CandidatePairs, origin_view: RcaPanelView) -> np.ndarray:
        view = self.signals.up_to(candidates.origin_year)
        rows = candidates.country_indices
        return np.column_stack([view.country(name, candidates.origin_year)[rows] for name in self.SIGNALS])


class MarketAccessFeatures:
    """Section 1: how much of the world's demand for the product the country can reach on favourable terms.

    agreement_market_share       demand in trade-agreement partners
    new_agreement_market_share   the same, each agreement weighted by exp(-(years in force - 1) / 3): newly opened markets
    complete_ban_market_share    demand in markets closed to the country by a complete ban (theirs or its own)
    partial_restriction_market_share  demand in markets with partial restrictions only
    """

    feature_names = ["agreement_market_share", "new_agreement_market_share", "complete_ban_market_share",
                     "partial_restriction_market_share", "log_agreement_partners"]
    monotone_directions = {"agreement_market_share": 1, "new_agreement_market_share": 1, "complete_ban_market_share": -1}

    def __init__(self, signals: ExternalSignals) -> None:
        self.signals = signals

    def compute(self, candidates: CandidatePairs, origin_view: RcaPanelView) -> np.ndarray:
        origin_year = candidates.origin_year
        pairs = (candidates.country_indices, candidates.product_indices)
        shares = _market_shares(self.signals, origin_view, origin_year)
        view = self.signals.up_to(origin_year)
        missing = np.full(len(candidates), np.nan)
        partner_count = (
            np.log1p(np.nan_to_num(view.pair("trade_agreement", origin_year)).sum(axis=1))[candidates.country_indices]
            if view.has("trade_agreement") else missing
        )
        return np.column_stack(
            [shares[name][pairs] if shares[name] is not None else missing
             for name in ("agreement", "new_agreement", "complete_ban", "partial_restriction")]
            + [partner_count]
        )


class TradeAgreementMarketAccess(StatelessRecommender):
    """Single signal: share of world demand for the product inside the country's trade-agreement partners."""

    name = "trade_agreement_market_access"

    def __init__(self, signals: ExternalSignals) -> None:
        self.signals = signals

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        agreement_share = _market_shares(self.signals, panel_view.up_to(candidates.origin_year), candidates.origin_year)["agreement"]
        if agreement_share is None:
            return np.zeros(len(candidates))
        return agreement_share[candidates.country_indices, candidates.product_indices]


class PairInstitutionFeatures:
    """Section 2: institutional, political and economic ties between exporter (row) and importer (column)."""

    PAIR_SIGNALS = ("trade_agreement", "both_wto", "common_language", "colonial_tie", "log_distance")
    COUNTRY_SIGNALS = ("log_gdp", "uncertainty", "sanctions_faced")
    feature_names = (
        [f"pair_{name}" for name in PAIR_SIGNALS]
        + ["pair_agreement_years_in_force"]
        + [f"{side}_{name}" for name in COUNTRY_SIGNALS for side in ("exporter", "importer")]
        + ["importer_sanctions_exporter", "exporter_sanctions_importer"]
    )
    # Gravity literature (Head & Mayer 2014): agreements, a common language and colonial ties raise trade, distance lowers it
    monotone_directions = {"pair_trade_agreement": 1, "pair_common_language": 1, "pair_colonial_tie": 1, "pair_log_distance": -1}

    def __init__(self, signals: ExternalSignals) -> None:
        self.signals = signals

    def compute(self, candidates: CandidatePairs, origin_view: RcaPanelView) -> np.ndarray:
        origin_year = candidates.origin_year
        view = self.signals.up_to(origin_year)
        exporters, importers = candidates.country_indices, candidates.product_indices
        columns = [view.pair(name, origin_year)[exporters, importers] for name in self.PAIR_SIGNALS]
        columns.append(
            agreement_years_in_force(self.signals, origin_year)[exporters, importers]
            if view.has("trade_agreement") else np.full(len(candidates), np.nan)
        )
        for name in self.COUNTRY_SIGNALS:
            country_values = view.country(name, origin_year)
            columns += [country_values[exporters], country_values[importers]]
        sanctions = view.pair("sanction_active", origin_year)
        columns += [sanctions[importers, exporters], sanctions[exporters, importers]]
        return np.column_stack(columns)


class SanctionsAndSubstitution:
    """Section 2: sanctions between exporter and importer, and pressure to find new partners.

    complete_ban_on_link: a complete ban blocks this link (importer bans all imports from the exporter, or the
        exporter bans all exports to the importer), and complete_ban_years_on_link for how long (long-standing bans)
    partial_restriction_on_link: only some goods are restricted in the direction of this link
    years_since_restriction_lifted: a restriction blocking the link ended 1-10 years ago (e.g. Qatar after the 2017-2021
        blockade): demand that was held back can come back
    financial_sanction_between / payment_restriction_between: either direction (payments are needed for trade)
    exporter_*_faced: how many countries put financial / payment sanctions on the exporter
    importer_imports_from_sanctioned_suppliers: share of the importer's imports of the product that still come
        from suppliers it sanctions
    importer_new_sanction_exposure: share of the importer's imports two years ago that came from suppliers it has
        started to sanction since (it needs replacements)
    exporter_markets_newly_closed: share of the exporter's sales two years ago that went to countries that have
        started to restrict imports from it since (it needs new customers)
    """

    feature_names = [
        "complete_ban_on_link",
        "complete_ban_years_on_link",
        "partial_restriction_on_link",
        "years_since_restriction_lifted",
        "financial_sanction_between",
        "payment_restriction_between",
        "exporter_financial_sanctions_faced",
        "exporter_payment_restrictions_faced",
        "importer_imports_from_sanctioned_suppliers",
        "importer_new_sanction_exposure",
        "exporter_markets_newly_closed",
    ]
    # Settled directions only: a complete ban (and a longer one) and blocked payments can only make the link less likely
    monotone_directions = {"complete_ban_on_link": -1, "complete_ban_years_on_link": -1, "payment_restriction_between": -1}

    def __init__(self, signals: ExternalSignals) -> None:
        self.signals = signals

    def compute(self, candidates: CandidatePairs, origin_view: RcaPanelView) -> np.ndarray:
        origin_year = candidates.origin_year
        view = self.signals.up_to(origin_year)
        if not view.has("complete_import_ban"):  # case-list fallback without the trade-sanction details
            return np.full((len(candidates), len(self.feature_names)), np.nan)
        exporters, importers = candidates.country_indices, candidates.product_indices
        earlier_year = max(origin_year - 2, origin_view.first_year, self.signals.first_year)

        def either_way(name: str) -> np.ndarray:
            values = view.pair(name, origin_year)
            return np.fmax(values, values.T)

        import_restriction = view.pair("import_restriction", origin_year)
        blocked_now = blocking_restrictions(view, origin_year, "any") > 0
        years_since_lifted = np.full(blocked_now.shape, np.nan)
        for years_ago in range(1, LIFTED_LOOKBACK_YEARS + 1):  # newest first: the most recent end counts
            year = origin_year - years_ago
            if year < self.signals.first_year:
                break
            lifted = (blocking_restrictions(view, year, "any") > 0) & ~blocked_now & np.isnan(years_since_lifted)
            years_since_lifted[lifted] = years_ago
        sanctions_now = view.pair("sanction_active", origin_year) > 0
        sanctions_before = view.pair("sanction_active", earlier_year) > 0
        restrictions_now = np.nan_to_num(import_restriction) > 0
        restrictions_before = np.nan_to_num(view.pair("import_restriction", earlier_year)) > 0

        flows_now = origin_view.export_values(origin_year)  # [exporter, importer]
        flows_before = origin_view.export_values(earlier_year)
        importer_totals_now, importer_totals_before = flows_now.sum(axis=0), flows_before.sum(axis=0)
        exporter_totals_before = flows_before.sum(axis=1)

        # [importer j, supplier s] -> transpose to [supplier, importer] to weight the flows
        from_sanctioned_suppliers = _divide((flows_now * sanctions_now.T).sum(axis=0), importer_totals_now)
        newly_sanctioned = sanctions_now & ~sanctions_before
        new_exposure = _divide((flows_before * newly_sanctioned.T).sum(axis=0), importer_totals_before)
        # [market k, exporter i] -> transpose to [exporter, market]
        newly_closed = restrictions_now & ~restrictions_before
        markets_closed = _divide((flows_before * newly_closed.T).sum(axis=1), exporter_totals_before)

        return np.column_stack([
            blocking_restrictions(view, origin_year, "complete")[exporters, importers],
            blocking_restrictions(view, origin_year, "complete_years")[exporters, importers],
            blocking_restrictions(view, origin_year, "partial")[exporters, importers],
            years_since_lifted[exporters, importers],
            either_way("financial_sanction_active")[exporters, importers],
            either_way("payment_restriction")[exporters, importers],
            view.country("financial_sanctions_faced", origin_year)[exporters],
            view.country("payment_restrictions_faced", origin_year)[exporters],
            from_sanctioned_suppliers[importers],
            new_exposure[importers],
            markets_closed[exporters],
        ])


def _divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=np.float64), where=denominator > 0)
