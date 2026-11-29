"""From ranking scores to decisions: calibrated probabilities and a confidence threshold.

Instead of forcing every country into a top-10 list, every candidate gets a probability of becoming a
positive, and only candidates above one global threshold count as predictions. A country with no strong
candidate gets no prediction; an active one can get many.

1. Calibration. Models score on different scales (logits, dot products, rank averages) and refits change the
   scale, so the calibrator maps a model's *percentile rank within the year's candidates* to a probability.
   Fitted on the validation years: isotonic regression (only assumes "higher rank = more likely") when the
   validation years hold enough positives, otherwise Platt scaling (a two-parameter logistic curve).
2. Threshold. The probability cut-off chosen on the validation years (DecisionSettings):
   - Section 1: the best F1, a balance between wrong predictions (precision) and missed new exports (recall).
   - Section 2: precision first. The best F0.5 (precision counts twice as much as recall), among cut-offs that
     are backed by at least `minimum_predictions` validation predictions, so that a cut-off is never chosen on
     2 lucky hits out of 2. Optionally (minimum_precision) only cut-offs whose validation precision is high enough
     even when judged cautiously (the lower end of a Wilson interval); if none qualifies, no predictions.
   Every rule also stores the F1 threshold as a reference, so the trade-off can be shown in the results.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

MINIMUM_POSITIVES_FOR_ISOTONIC = 300


@dataclass(frozen=True)
class DecisionSettings:
    """How the probability threshold is chosen on the validation years."""

    beta: float = 1.0  # F-beta: 1 = balanced, 0.5 = precision counts twice as much as recall
    minimum_precision: Optional[float] = None  # cautious validation precision a threshold must reach (None = any)
    precision_confidence_z: float = 1.0  # width of the Wilson interval used for the cautious precision
    minimum_predictions: int = 1  # validation predictions a threshold must be backed by

    def description(self) -> str:
        text = "F1" if self.beta == 1.0 else f"F{self.beta:g}"
        if self.minimum_predictions > 1:
            text += f", ≥ {self.minimum_predictions} validation predictions"
        if self.minimum_precision is not None:
            text += f", cautious precision ≥ {self.minimum_precision:.0%}"
        return text
CALIBRATION_BIN_EDGES = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)


def percentile_ranks(scores: np.ndarray) -> np.ndarray:
    """Rank of every score among all candidates of the same year, scaled to (0, 1]."""
    return rankdata(scores, method="average") / max(len(scores), 1)


def _log_odds(ranks: np.ndarray) -> np.ndarray:
    clipped = np.clip(ranks, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


class ProbabilityCalibrator:
    """Maps the percentile rank of a score (within its year's candidates) to a probability of a positive."""

    def __init__(self) -> None:
        self.method: Optional[str] = None
        self._isotonic: Optional[IsotonicRegression] = None
        self._logistic: Optional[LogisticRegression] = None

    def fit(self, score_sets: Sequence[np.ndarray], label_sets: Sequence[np.ndarray]) -> "ProbabilityCalibrator":
        ranks = np.concatenate([percentile_ranks(scores) for scores in score_sets])
        labels = np.concatenate([np.asarray(labels, dtype=float) for labels in label_sets])
        if labels.sum() >= MINIMUM_POSITIVES_FOR_ISOTONIC:
            self.method = "isotonic"
            self._isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip").fit(ranks, labels)
        else:
            self.method = "platt"
            self._logistic = LogisticRegression(C=100.0, max_iter=1000).fit(_log_odds(ranks)[:, None], labels.astype(int))
        return self

    def probabilities(self, scores: np.ndarray) -> np.ndarray:
        ranks = percentile_ranks(scores)
        if self.method == "isotonic":
            return self._isotonic.predict(ranks)
        return self._logistic.predict_proba(_log_odds(ranks)[:, None])[:, 1]


def threshold_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    """Predictions = candidates with probability >= threshold."""
    return prediction_metrics(labels, np.asarray(probabilities) >= threshold)


def top_count_mask(scores: np.ndarray, count: int) -> np.ndarray:
    """True for the `count` highest-scoring candidates (a prediction budget instead of a threshold)."""
    predicted = np.zeros(len(scores), dtype=bool)
    if count > 0:
        predicted[np.argsort(-np.asarray(scores), kind="stable")[:count]] = True
    return predicted


def prediction_metrics(labels: np.ndarray, predicted: np.ndarray) -> dict:
    """Predictions, hits, precision, recall and F1 of a boolean prediction mask."""
    labels = np.asarray(labels, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)
    hits = int((predicted & labels).sum())
    prediction_count = int(predicted.sum())
    positive_count = int(labels.sum())
    precision = hits / prediction_count if prediction_count else float("nan")
    recall = hits / positive_count if positive_count else float("nan")
    f1 = 2 * hits / (prediction_count + positive_count) if (prediction_count + positive_count) else float("nan")
    return {"predictions": prediction_count, "hits": hits, "precision": precision, "recall": recall, "f1": f1}


def wilson_lower_bound(successes: np.ndarray, trials: np.ndarray, z: float) -> np.ndarray:
    """Lower end of the Wilson score interval for a share: a cautious estimate that shrinks small samples."""
    successes, trials = np.asarray(successes, dtype=float), np.asarray(trials, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = successes / trials
        centre = share + z ** 2 / (2 * trials)
        margin = z * np.sqrt(share * (1 - share) / trials + z ** 2 / (4 * trials ** 2))
        bound = (centre - margin) / (1 + z ** 2 / trials)
    return np.where(trials > 0, bound, 0.0)


def choose_threshold(probabilities: np.ndarray, labels: np.ndarray, settings: "DecisionSettings" = DecisionSettings()) -> float:
    """Probability cut-off with the best F-beta among the allowed cut-offs (ties: the higher cut-off).

    Returns +inf (no predictions at all) when no cut-off reaches the cautious minimum precision.
    """
    labels = np.asarray(labels, dtype=bool)
    order = np.argsort(-np.asarray(probabilities), kind="stable")
    sorted_probabilities = np.asarray(probabilities)[order]
    cumulative_hits = np.cumsum(labels[order])
    # Only cut between different probability values: the last position of every distinct value
    is_cut = np.append(sorted_probabilities[1:] != sorted_probabilities[:-1], True)
    prediction_counts = np.arange(1, len(order) + 1)[is_cut]
    hits = cumulative_hits[is_cut]
    beta_squared = settings.beta ** 2
    f_beta = (1 + beta_squared) * hits / (beta_squared * labels.sum() + prediction_counts)
    allowed = prediction_counts >= settings.minimum_predictions
    if settings.minimum_precision is not None:
        allowed &= wilson_lower_bound(hits, prediction_counts, settings.precision_confidence_z) >= settings.minimum_precision
    if not allowed.any() or labels.sum() == 0:
        return float("inf")
    candidate_scores = np.where(allowed, f_beta, -1.0)
    best = int(np.flatnonzero(candidate_scores == candidate_scores.max())[0])
    return float(sorted_probabilities[is_cut][best])


def choose_f1_threshold(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Probability cut-off with the highest F1 (kept for compatibility; same as choose_threshold with defaults)."""
    return choose_threshold(probabilities, labels, DecisionSettings())


@dataclass
class DecisionRule:
    """Calibrator + threshold of one model, chosen on the validation years."""

    model_name: str
    calibrator: ProbabilityCalibrator
    threshold: float  # +inf = the model makes no predictions (nothing was confident enough on validation)
    validation_metrics: dict = field(default_factory=dict)
    settings: DecisionSettings = field(default_factory=DecisionSettings)
    reference_threshold: float = float("inf")  # the plain F1 threshold, for comparison
    validation_base_rate: float = float("nan")  # share of validation candidates that came true (for the level shift)

    @classmethod
    def fit(
        cls,
        model_name: str,
        validation_scores: Sequence[np.ndarray],
        validation_labels: Sequence[np.ndarray],
        settings: DecisionSettings = DecisionSettings(),
    ) -> "DecisionRule":
        calibrator = ProbabilityCalibrator().fit(validation_scores, validation_labels)
        probabilities = np.concatenate([calibrator.probabilities(scores) for scores in validation_scores])
        labels = np.concatenate(validation_labels)
        threshold = choose_threshold(probabilities, labels, settings)
        reference_threshold = choose_threshold(probabilities, labels, DecisionSettings())
        return cls(model_name, calibrator, threshold, threshold_metrics(labels, probabilities, threshold), settings,
                   reference_threshold, float(np.mean(labels)) if len(labels) else float("nan"))

    @property
    def makes_predictions(self) -> bool:
        return bool(np.isfinite(self.threshold))

    def probabilities(self, scores: np.ndarray) -> np.ndarray:
        return self.calibrator.probabilities(scores)

    def summary(self) -> dict:
        return {
            "model": self.model_name,
            "calibration": self.calibrator.method,
            "decision_rule": self.settings.description(),
            "threshold": self.threshold if self.makes_predictions else np.nan,
            "makes_predictions": self.makes_predictions,
            **{f"validation_{name}": value for name, value in self.validation_metrics.items()},
        }


def calibration_bins(labels: np.ndarray, probabilities: np.ndarray, bin_edges: Sequence[float] = CALIBRATION_BIN_EDGES) -> pd.DataFrame:
    """Candidates, positives and mean predicted probability per probability band (for reliability charts)."""
    bands = pd.cut(probabilities, bins=list(bin_edges), include_lowest=True)
    table = pd.DataFrame({"band": bands, "probability": probabilities, "happened": np.asarray(labels, dtype=float)})
    summary = table.groupby("band", observed=True).agg(
        candidates=("happened", "size"), positives=("happened", "sum"), mean_probability=("probability", "mean")
    ).reset_index()
    summary["band"] = summary["band"].astype(str)
    return summary
