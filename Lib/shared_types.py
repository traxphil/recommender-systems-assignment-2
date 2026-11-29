"""Data containers and the interface shared by every export recommender.

(Named `shared_types.py` rather than `types.py` so it can never shadow Python's built-in `types` module.)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, Sequence

import numpy as np

if TYPE_CHECKING:
    from Lib.rca_panel import RcaPanelView

# How a trained model reacts when a new year of outcomes is revealed during the walk-forward:
#   frozen   - never changes after the initial training
#   refit    - retrains from scratch on everything known so far
#   adaptive - model-specific emphasis on the newest data (BPR: warm start, combiner: recency weights)
UpdatePolicy = Literal["frozen", "refit", "adaptive"]
UPDATE_POLICIES: tuple[UpdatePolicy, ...] = ("frozen", "refit", "adaptive")


@dataclass(frozen=True)
class CandidatePairs:
    """Country-product pairs that a country does not export yet at the origin year.

    Indices point into the panel's country and product axes.
    """

    origin_year: int
    country_indices: np.ndarray
    product_indices: np.ndarray

    def __len__(self) -> int:
        return len(self.country_indices)


@dataclass(frozen=True)
class LabeledCandidates:
    """Candidates at an origin year plus the outcome revealed at the label year."""

    candidates: CandidatePairs
    label_year: int
    labels: np.ndarray  # bool: True = the country started exporting the product competitively

    @property
    def origin_year(self) -> int:
        return self.candidates.origin_year


@dataclass(frozen=True)
class ForecastRecord:
    """One year of walk-forward output: what was predicted at the origin and what actually happened."""

    label_year: int
    candidates: CandidatePairs
    scores: np.ndarray
    labels: np.ndarray


class ExportRecommender(Protocol):
    """Interface used by the tuning code and the walk-forward loop."""

    name: str

    def fit(
        self,
        panel_view: RcaPanelView,
        training_sets: Sequence[LabeledCandidates],
        validation_sets: Sequence[LabeledCandidates] = (),
    ) -> None:
        """Train on everything visible in `panel_view` (models may ignore the labeled sets)."""

    def update(
        self,
        revealed_set: LabeledCandidates,
        panel_view: RcaPanelView,
        update_policy: UpdatePolicy,
    ) -> None:
        """Learn from a newly revealed year of outcomes."""

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        """Higher score = more likely that the country starts exporting the product."""


class StatelessRecommender:
    """Base class for memory-based models.

    They have no trained parameters: every score is recomputed from the panel visible at
    scoring time, so they adapt to new years automatically and `fit` / `update` do nothing.
    """

    name = "stateless"

    def fit(
        self,
        panel_view: RcaPanelView,
        training_sets: Sequence[LabeledCandidates],
        validation_sets: Sequence[LabeledCandidates] = (),
    ) -> None:
        return None

    def update(
        self,
        revealed_set: LabeledCandidates,
        panel_view: RcaPanelView,
        update_policy: UpdatePolicy,
    ) -> None:
        return None

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        raise NotImplementedError
