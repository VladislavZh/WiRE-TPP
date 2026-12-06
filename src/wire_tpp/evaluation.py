"""Likelihood and clustering of a partition under a model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from wire_tpp.data import DatasetPartition


def _contingency(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    _, row = np.unique(labels, return_inverse=True)
    _, column = np.unique(predictions, return_inverse=True)
    table = np.zeros((row.max() + 1, column.max() + 1), dtype=np.int64)
    np.add.at(table, (row, column), 1)
    return table


def purity(labels: np.ndarray, predictions: np.ndarray) -> float:
    table = _contingency(labels, predictions)
    return float(table.max(axis=0).sum() / table.sum())


def adjusted_rand_index(labels: np.ndarray, predictions: np.ndarray) -> float:
    table = _contingency(labels, predictions).astype(np.float64)

    def pairs(values):
        return np.sum(values * (values - 1.0) / 2.0)

    agreement, row_pairs, column_pairs = pairs(table), pairs(table.sum(1)), pairs(table.sum(0))
    total_pairs = table.sum() * (table.sum() - 1.0) / 2.0
    if total_pairs == 0.0:
        return 1.0
    expected = row_pairs * column_pairs / total_pairs
    maximum = 0.5 * (row_pairs + column_pairs)
    return float((agreement - expected) / max(maximum - expected, 1e-12))


def clustering_summary(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    """Purity and ARI of the most probable clusters; -1 for unlabeled data."""
    if np.asarray(labels).size and np.all(np.asarray(labels) < 0):
        return {"purity": -1.0, "ari": -1.0}
    predictions = probabilities.argmax(axis=1)
    return {
        "purity": purity(labels, predictions),
        "ari": adjusted_rand_index(labels, predictions),
    }


@dataclass(frozen=True)
class Evaluation:
    """Scores of the sequences of a partition: log p_k(X) (N, K), the mixture log-likelihood
    (N,) and the posterior cluster probabilities (N, K), with their summaries."""

    cluster_scores: Tensor
    log_likelihood: Tensor
    probabilities: Tensor
    nll_per_exposure: float
    nll_per_event: float
    purity: float
    ari: float

    def summary(self) -> dict[str, float]:
        return dict(
            nll_per_exposure=self.nll_per_exposure,
            nll_per_event=self.nll_per_event,
            purity=self.purity,
            ari=self.ari,
        )

    def cluster_table(self, labels: np.ndarray) -> dict:
        """Soft sizes of the clusters and, for labeled data, the cluster-by-class counts of the
        most probable clusters."""
        table = None
        if len(labels) and labels.min() >= 0:
            classes = int(labels.max()) + 1
            table = np.zeros((self.probabilities.shape[1], classes), dtype=np.int64)
            np.add.at(table, (self.probabilities.argmax(1).numpy(), labels), 1)
            table = table.tolist()
        return dict(mass=self.probabilities.sum(0).tolist(), table=table)


@torch.no_grad()
def evaluate(model, partition: DatasetPartition, batch: int) -> Evaluation:
    """Scores the partition in batches of consecutive sequences; leaves the model in evaluation
    mode. The batches are part of the protocol: the evaluation draws of the mixture are fixed
    by the data of each batch."""
    model.eval()
    sequences = partition.sequences
    pieces = [
        model(sequences[start : start + batch]).cpu() for start in range(0, len(sequences), batch)
    ]
    scores = torch.cat(pieces)
    logits = scores + model.log_weights().cpu()[None]
    log_likelihood = torch.logsumexp(logits, dim=1)
    probabilities = torch.softmax(logits, dim=1)
    clustering = clustering_summary(partition.labels, probabilities.numpy())
    return Evaluation(
        cluster_scores=scores,
        log_likelihood=log_likelihood,
        probabilities=probabilities,
        nll_per_exposure=float(-log_likelihood.sum() / partition.exposure),
        nll_per_event=float(-log_likelihood.sum() / max(1, partition.event_count)),
        purity=clustering["purity"],
        ari=clustering["ari"],
    )
