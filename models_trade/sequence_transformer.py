"""A small transformer over each candidate pair's recent history (sequence-aware recommendation, book ch. 7).

Input for a candidate pair (row r, column c) at origin year t: one token per year t-7 ... t with
    log RCA, log export value, competitive?, product-space density,
    row log total, column log total, row log diversity, column log ubiquity
plus learned embeddings of the row and the column (the collaborative part, like the user and item
factors of ch. 5). Self-attention over the years reads trajectories directly (rising, re-entering,
stalling) instead of relying on hand-made lag features; the token of the origin year summarises the history.

Training: binary cross-entropy on all positives plus freshly sampled negatives every epoch
(`negatives_per_positive`); early stopping on the validation years picks the number of epochs.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn

from Lib.evaluation import summarize_ranking_metrics
from Lib.rca_panel import RcaPanelView
from Lib.shared_types import CandidatePairs, LabeledCandidates, UpdatePolicy
from Lib.torch_training import TrainingHistory, resolve_device, train_network
from models_trade.history_features import clipped_log_rca, log_millions
from models_trade.product_space_density import product_similarity_matrix

CHANNEL_NAMES = (
    "log_rca",
    "log_value",
    "is_competitive",
    "density",
    "row_log_total",
    "column_log_total",
    "row_log_diversity",
    "column_log_ubiquity",
)
PREDICTION_BATCH_SIZE = 8192


def yearly_channel_matrix(year_view: RcaPanelView, year: int) -> np.ndarray:
    """Channels x rows x columns for one year, computed from that year's data only."""
    rca = year_view.rca(year)
    values = year_view.export_values(year)
    competitive = year_view.exports_competitively(year)
    competitive_float = competitive.astype(np.float64)

    similarity = product_similarity_matrix(competitive, "proximity")
    total_similarity = similarity.sum(axis=0)
    density = np.divide(
        competitive_float @ similarity, total_similarity, out=np.zeros(competitive.shape), where=total_similarity > 0
    )

    shape = rca.shape
    return np.stack(
        [
            clipped_log_rca(rca),
            log_millions(values),
            competitive_float,
            density,
            np.broadcast_to(log_millions(values.sum(axis=1))[:, None], shape),
            np.broadcast_to(log_millions(values.sum(axis=0))[None, :], shape),
            np.broadcast_to(np.log1p(competitive.sum(axis=1))[:, None], shape),
            np.broadcast_to(np.log1p(competitive.sum(axis=0))[None, :], shape),
        ]
    ).astype(np.float32)


class YearlyChannels:
    """Cache of the per-year channel matrices, shared by all copies of a model (contents never change)."""

    def __init__(self) -> None:
        self._matrices_by_year: dict[int, np.ndarray] = {}
        self._stacked_tensor: Optional[torch.Tensor] = None
        self._stacked_last_year: Optional[int] = None

    def __deepcopy__(self, memo: dict) -> "YearlyChannels":
        return self

    def stacked(self, panel_view: RcaPanelView, last_year: int, device: torch.device) -> torch.Tensor:
        """Tensor [years first_year..last_year, channels, rows, columns]; never contains a year after `last_year`."""
        if last_year > panel_view.latest_year:
            raise ValueError(f"The view ends in {panel_view.latest_year}; cannot stack channels up to {last_year}.")
        year_count = last_year - panel_view.first_year + 1
        cached = self._stacked_tensor
        if cached is None or cached.device.type != device.type or self._stacked_last_year < last_year:
            matrices = []
            for year in range(panel_view.first_year, last_year + 1):
                if year not in self._matrices_by_year:
                    self._matrices_by_year[year] = yearly_channel_matrix(panel_view.up_to(year), year)
                matrices.append(self._matrices_by_year[year])
            self._stacked_tensor = torch.from_numpy(np.stack(matrices)).to(device)
            self._stacked_last_year = last_year
        return self._stacked_tensor[:year_count]


class PairHistoryNetwork(nn.Module):
    def __init__(
        self,
        channel_count: int,
        row_count: int,
        column_count: int,
        history_years: int,
        model_width: int,
        head_count: int,
        layer_count: int,
        embedding_width: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(channel_count, model_width)
        self.year_position = nn.Parameter(torch.randn(history_years, model_width) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            model_width, head_count, dim_feedforward=2 * model_width, dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, layer_count, enable_nested_tensor=False)
        self.row_embedding = nn.Embedding(row_count, embedding_width)
        self.column_embedding = nn.Embedding(column_count, embedding_width)
        nn.init.normal_(self.row_embedding.weight, std=0.05)
        nn.init.normal_(self.column_embedding.weight, std=0.05)
        combined_width = model_width + 2 * embedding_width
        self.output_head = nn.Sequential(
            nn.LayerNorm(combined_width),
            nn.Linear(combined_width, model_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_width, 1),
        )

    def forward(self, histories: torch.Tensor, row_indices: torch.Tensor, column_indices: torch.Tensor) -> torch.Tensor:
        """histories: [batch, years (oldest first), channels] -> one logit per pair."""
        hidden = self.encoder(self.input_projection(histories) + self.year_position)
        origin_year_summary = hidden[:, -1]
        combined = torch.cat([origin_year_summary, self.row_embedding(row_indices), self.column_embedding(column_indices)], dim=1)
        return self.output_head(combined).squeeze(1)


class SequenceTransformerRanker:
    def __init__(
        self,
        history_years: int = 8,
        model_width: int = 64,
        head_count: int = 4,
        layer_count: int = 2,
        embedding_width: int = 16,
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 1024,
        negatives_per_positive: int = 30,
        max_epochs: int = 60,
        patience: int = 6,
        adaptive_update_fraction: float = 0.25,
        recency_half_life_years: float = 3.0,
        selection_metric: str = "mean_row_average_precision",
        top_k: int = 10,
        device: str = "auto",
        random_seed: int = 0,
        name: str = "sequence_transformer",
    ) -> None:
        self.history_years = history_years
        self.network_settings = dict(
            history_years=history_years, model_width=model_width, head_count=head_count,
            layer_count=layer_count, embedding_width=embedding_width, dropout=dropout,
        )
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.negatives_per_positive = negatives_per_positive
        self.max_epochs = max_epochs
        self.patience = patience
        self.adaptive_update_fraction = adaptive_update_fraction
        self.recency_half_life_years = recency_half_life_years
        self.selection_metric = selection_metric
        self.top_k = top_k
        self.device = resolve_device(device)
        self.random_seed = random_seed
        self.name = name

        self.channels = YearlyChannels()
        self.network: Optional[PairHistoryNetwork] = None
        self.selected_epoch_count: Optional[int] = None
        self.early_stopping_history: Optional[TrainingHistory] = None
        self._channel_mean: Optional[torch.Tensor] = None
        self._channel_std: Optional[torch.Tensor] = None
        self._training_sets: list[LabeledCandidates] = []
        self._latest_panel_view: Optional[RcaPanelView] = None
        self._pending_update_policy: Optional[UpdatePolicy] = None
        self._random_generator = np.random.default_rng(random_seed)

    # ----- ExportRecommender interface -----

    def fit(
        self,
        panel_view: RcaPanelView,
        training_sets: Sequence[LabeledCandidates],
        validation_sets: Sequence[LabeledCandidates] = (),
    ) -> None:
        """With validation sets: early stopping chooses the epoch count. Without: train for that many epochs."""
        self._training_sets = list(training_sets)
        self._latest_panel_view = panel_view
        self._pending_update_policy = None

        # Validation candidates are scored with data up to their own origin year (never later)
        last_needed_year = max([panel_view.latest_year] + [labeled_set.origin_year for labeled_set in validation_sets])
        channel_view = panel_view.panel.up_to(last_needed_year) if validation_sets else panel_view
        channel_tensor = self.channels.stacked(channel_view, last_needed_year, self.device)

        self._new_network(panel_view, channel_tensor)
        samples = self._training_samples(use_recency_weights=False)
        optimizer = self._new_optimizer()
        if validation_sets:
            history = train_network(
                self.network,
                lambda: self._run_one_epoch(samples, channel_tensor, optimizer),
                compute_validation_score=lambda: self._validation_score(validation_sets, channel_tensor),
                max_epochs=self.max_epochs,
                patience=self.patience,
            )
            self.selected_epoch_count = history.best_epoch_count
            self.early_stopping_history = history
        else:
            if self.selected_epoch_count is None:
                raise ValueError("Fit with validation sets first so the number of epochs can be chosen.")
            train_network(
                self.network,
                lambda: self._run_one_epoch(samples, channel_tensor, optimizer),
                fixed_epoch_count=self.selected_epoch_count,
            )

    def update(self, revealed_set: LabeledCandidates, panel_view: RcaPanelView, update_policy: UpdatePolicy) -> None:
        """Remember the revealed year; training happens once, right before the next forecast (lazy)."""
        if update_policy == "frozen":
            return
        self._training_sets.append(revealed_set)
        self._latest_panel_view = panel_view
        self._pending_update_policy = update_policy

    def score(self, candidates: CandidatePairs, panel_view: RcaPanelView) -> np.ndarray:
        if self._pending_update_policy is not None:
            self._train_after_update(self._pending_update_policy)
        channel_tensor = self.channels.stacked(panel_view, candidates.origin_year, self.device)
        return self._predict(
            np.full(len(candidates), candidates.origin_year), candidates.country_indices, candidates.product_indices, channel_tensor
        )

    # ----- training internals -----

    def _new_network(self, panel_view: RcaPanelView, channel_tensor: torch.Tensor) -> None:
        torch.manual_seed(self.random_seed)
        self.network = PairHistoryNetwork(
            len(CHANNEL_NAMES), panel_view.country_count, panel_view.product_count, **self.network_settings
        ).to(self.device)
        # Standardize every channel with statistics of the training years only
        training_years = channel_tensor[: panel_view.latest_year - panel_view.first_year + 1]
        self._channel_mean = training_years.mean(dim=(0, 2, 3))
        self._channel_std = training_years.std(dim=(0, 2, 3)).clamp(min=1e-6)

    def _new_optimizer(self, learning_rate_factor: float = 1.0) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.network.parameters(), lr=self.learning_rate * learning_rate_factor, weight_decay=self.weight_decay
        )

    def _training_samples(self, use_recency_weights: bool) -> dict[str, np.ndarray]:
        sets = self._training_sets
        newest_label_year = max(labeled_set.label_year for labeled_set in sets)
        return {
            "origin_years": np.concatenate([np.full(len(s.labels), s.origin_year) for s in sets]),
            "rows": np.concatenate([s.candidates.country_indices for s in sets]),
            "columns": np.concatenate([s.candidates.product_indices for s in sets]),
            "labels": np.concatenate([s.labels for s in sets]).astype(np.float32),
            "weights": np.concatenate([
                np.full(len(s.labels), 0.5 ** ((newest_label_year - s.label_year) / self.recency_half_life_years)
                        if use_recency_weights else 1.0)
                for s in sets
            ]).astype(np.float32),
        }

    def _histories(self, channel_tensor: torch.Tensor, origin_years, rows, columns) -> torch.Tensor:
        """[batch, history_years, channels]: the years origin-7 ... origin of every pair (clamped at the first year)."""
        first_year = self._latest_panel_view.first_year
        offsets = torch.arange(self.history_years - 1, -1, -1, device=self.device)
        origin_positions = torch.as_tensor(np.asarray(origin_years) - first_year, device=self.device)
        year_positions = (origin_positions[:, None] - offsets[None, :]).clamp(min=0)
        row_tensor = torch.as_tensor(rows, device=self.device)
        column_tensor = torch.as_tensor(columns, device=self.device)
        histories = channel_tensor[year_positions, :, row_tensor[:, None], column_tensor[:, None]]
        return (histories - self._channel_mean) / self._channel_std

    def _run_one_epoch(self, samples: dict[str, np.ndarray], channel_tensor: torch.Tensor, optimizer) -> float:
        positive_positions = np.flatnonzero(samples["labels"] > 0.5)
        negative_positions = np.flatnonzero(samples["labels"] <= 0.5)
        negative_count = min(len(negative_positions), self.negatives_per_positive * max(len(positive_positions), 1))
        epoch_positions = np.concatenate(
            [positive_positions, self._random_generator.choice(negative_positions, negative_count, replace=False)]
        )
        self._random_generator.shuffle(epoch_positions)

        loss_function = nn.BCEWithLogitsLoss(reduction="none")
        total_loss = 0.0
        for batch_start in range(0, len(epoch_positions), self.batch_size):
            batch = epoch_positions[batch_start: batch_start + self.batch_size]
            histories = self._histories(channel_tensor, samples["origin_years"][batch], samples["rows"][batch], samples["columns"][batch])
            logits = self.network(
                histories,
                torch.as_tensor(samples["rows"][batch], device=self.device),
                torch.as_tensor(samples["columns"][batch], device=self.device),
            )
            weights = torch.as_tensor(samples["weights"][batch], device=self.device)
            losses = loss_function(logits, torch.as_tensor(samples["labels"][batch], device=self.device))
            loss = (losses * weights).sum() / weights.sum()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(batch)
        return total_loss / len(epoch_positions)

    @torch.no_grad()
    def _predict(self, origin_years, rows, columns, channel_tensor: torch.Tensor) -> np.ndarray:
        was_training = self.network.training
        self.network.eval()
        logits = []
        for batch_start in range(0, len(rows), PREDICTION_BATCH_SIZE):
            batch = slice(batch_start, batch_start + PREDICTION_BATCH_SIZE)
            histories = self._histories(channel_tensor, origin_years[batch], rows[batch], columns[batch])
            logits.append(
                self.network(
                    histories,
                    torch.as_tensor(rows[batch], device=self.device),
                    torch.as_tensor(columns[batch], device=self.device),
                ).float().cpu().numpy()
            )
        self.network.train(was_training)
        return np.concatenate(logits) if logits else np.zeros(0)

    def _validation_score(self, validation_sets: Sequence[LabeledCandidates], channel_tensor: torch.Tensor) -> float:
        metrics = []
        for labeled_set in validation_sets:
            candidates = labeled_set.candidates
            scores = self._predict(
                np.full(len(candidates), candidates.origin_year), candidates.country_indices, candidates.product_indices, channel_tensor
            )
            metrics.append(
                summarize_ranking_metrics(labeled_set.labels, scores, candidates.country_indices, self.top_k)[self.selection_metric]
            )
        return float(np.nanmean(metrics)) if not np.all(np.isnan(metrics)) else float("nan")

    def _train_after_update(self, update_policy: UpdatePolicy) -> None:
        """refit: new network, selected epoch count. adaptive: continue training, recent years weigh more."""
        view = self._latest_panel_view
        channel_tensor = self.channels.stacked(view, view.latest_year, self.device)
        if update_policy == "refit":
            self._new_network(view, channel_tensor)
            samples = self._training_samples(use_recency_weights=False)
            epoch_count = self.selected_epoch_count
        else:
            samples = self._training_samples(use_recency_weights=True)
            epoch_count = max(1, round(self.selected_epoch_count * self.adaptive_update_fraction))
        optimizer = self._new_optimizer()
        train_network(self.network, lambda: self._run_one_epoch(samples, channel_tensor, optimizer), fixed_epoch_count=epoch_count)
        self._pending_update_policy = None
