"""The choices of a merge-and-split move: which cluster to free, and how to cut another in two.

The cut is made on score features. For sequence i of cluster k these are the gradients of
log p_k(X_i) in a log-intensity offset of every event type (the count of the type less the count
the cluster expects once the random effects of the sequence have taken what they can) and in the
mixing logits of the cluster (which prototypes the sequence draws on, more or less than the
cluster). Groups that differ in their rates part along the first, groups that differ only in
their dynamics along the second.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
from torch import Tensor


@contextmanager
def frozen(parameters):
    """Exclude parameters from the gradient, and so from Adam, inside the block."""
    states = [p.requires_grad for p in parameters]
    for p in parameters:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, state in zip(parameters, states, strict=True):
            p.requires_grad_(state)


def merge_losses(cluster_scores: Tensor, log_weights: Tensor) -> Tensor:
    """(K, K) loss of the summed marginal log-likelihood when cluster j (column) is deleted and
    its weight given to cluster i (row)."""
    s, w = cluster_scores.double(), log_weights.double()
    base = torch.logsumexp(s + w[None], 1).sum()
    k = s.shape[1]
    loss = torch.full((k, k), float("inf"), dtype=torch.float64)
    for i in range(k):
        for j in range(k):
            if i != j:
                weights = w.clone()
                weights[i] = torch.logaddexp(w[i], w[j])
                keep = [c for c in range(k) if c != j]
                loss[i, j] = base - torch.logsumexp(s[:, keep] + weights[keep][None], 1).sum()
    return loss


def freed_cluster(cluster_scores: Tensor, log_weights: Tensor) -> tuple[int, int, float]:
    """(j, i, loss): the cluster whose deletion loses the least likelihood, its best absorber
    and that loss. A dead cluster loses nothing, so it is freed first."""
    loss = merge_losses(cluster_scores, log_weights).numpy()
    into = loss.argmin(0)
    j = int(np.argmin(loss[into, np.arange(loss.shape[1])]))
    return j, int(into[j]), float(loss[into[j], j])


def two_group_cut(
    features: np.ndarray, rng: np.random.Generator, starts: int = 10, iterations: int = 50
) -> np.ndarray:
    """Side (True / False) of every row in the best of `starts` random 2-means cuts, the one
    with the largest between-group sum of squares."""
    x = features - features.mean(0)
    best, side = -1.0, np.zeros(len(x), dtype=bool)
    for _ in range(starts):
        centers = x[rng.choice(len(x), 2, replace=False)]
        for _ in range(iterations):
            group = ((x[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
            if group.min() == group.max():
                break
            moved = np.stack([x[group == g].mean(0) for g in range(2)])
            if np.allclose(moved, centers):
                break
            centers = moved
        if group.min() != group.max():
            between = sum((group == g).sum() * (x[group == g].mean(0) ** 2).sum() for g in range(2))
            if between > best:
                best, side = float(between), group == 1
    return side


def _own(values: Tensor, owner: Tensor) -> Tensor:
    """Row i of `values` (N, K, ...) at the cluster owner[i]."""
    return values[torch.arange(len(owner)), owner.to(values.device)]


def _chunked_gradients(model, trace, offsets, owner, draw_chunk: int) -> list[Tensor]:
    """Gradients of log mean_s exp(a_s) accumulated chunk by chunk of the draws: the
    softmax(a)-weighted mean of the gradients of the draws, with a running maximum, so only
    the graph of one chunk is held."""
    totals, norm, peak = [torch.zeros_like(o) for o in offsets], None, None

    def per_path(values, like):
        return values.view((-1,) + (1,) * (like.dim() - 1))

    for piece in model.draw_scores(trace, *offsets, chunk=draw_chunk):
        a = _own(piece, owner)
        top = a.detach().max(1).values
        if peak is not None:
            top = torch.maximum(peak, top)
            scale = torch.exp(peak - top)
            totals, norm = [g * per_path(scale, g) for g in totals], norm * scale
        weight = torch.exp(a.detach() - top[:, None])
        found = torch.autograd.grad((weight * a).sum(), offsets, retain_graph=True)
        totals = [g + h for g, h in zip(totals, found, strict=True)]
        norm, peak = weight.sum(1) if norm is None else norm + weight.sum(1), top
    return [g / per_path(norm, g) for g in totals]


def score_features(model, sequences, owner: np.ndarray, batch: int, draw_chunk=None) -> np.ndarray:
    """(N, C + C L) gradients of every sequence for its own cluster `owner[i]`, in evaluation
    mode at fixed parameters; one backward pass per batch of sequences, or per `draw_chunk`
    draws of a batch when memory is short."""
    model.eval()
    rows = []
    with frozen(list(model.parameters())):
        for start in range(0, len(sequences), batch):
            part = sequences[start : start + batch]
            with torch.no_grad():
                trace = model.network(part)
            own = torch.as_tensor(owner[start : start + batch])
            zeros = trace.event_rates.new_zeros
            offsets = (
                zeros(len(part), model.n_clusters, model.n_marks, requires_grad=True),
                zeros(len(part), *model.logit_mix.shape, requires_grad=True),
            )
            with torch.enable_grad():
                if draw_chunk:
                    gradients = _chunked_gradients(model, trace, offsets, own, draw_chunk)
                else:
                    score = model.cluster_scores(trace, *offsets)
                    gradients = torch.autograd.grad(_own(score, own).sum(), offsets)
            own_rows = [_own(g, own).flatten(1) for g in gradients]
            rows.append(torch.cat(own_rows, -1).double().cpu().numpy())
    return np.concatenate(rows)


def normalized_groups(scores: np.ndarray, n_marks: int) -> np.ndarray:
    """The rate scores and the mixing scores, each divided by its root-mean-square, so neither
    dominates the cut by its units."""
    groups = (scores[:, :n_marks], scores[:, n_marks:])
    return np.concatenate([x / max(float(np.sqrt((x**2).mean())), 1e-300) for x in groups], 1)
