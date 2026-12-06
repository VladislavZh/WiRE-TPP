"""Merge-and-split move (Ueda, Nakano, Ghahramani and Hinton, 2000).

A mixture fitted by gradient steps can keep two groups under one cluster while another cluster
is dead or holds a copy of a class; such states are fixed points of the marginal gradient. Before
some validations the move frees the cluster whose deletion loses the least likelihood, tries
every other cluster as the one to split into the freed slot, and keeps the best candidate if
held-out data do not contradict it. The number of clusters never changes and no labels are used.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch

from wire_tpp.evaluation import Evaluation, evaluate
from wire_tpp.seeds import stream_seed
from wire_tpp.split_scores import (
    freed_cluster,
    frozen,
    normalized_groups,
    score_features,
    two_group_cut,
)


@dataclass(frozen=True)
class MoveConfig:
    """The move is tried before the validations numbered `checks`, on a fixed `subset` of the
    training sequences. A candidate is refitted with the network frozen: `fixed_passes` over the
    sequences it reassigns at one-hot responsibilities, then `free_passes` of the marginal
    likelihood over the subset."""

    checks: tuple[int, ...] = tuple(range(5, 28, 3))
    subset: int = 512
    fixed_passes: float = 6
    free_passes: float = 2
    batch: int = 32
    min_split_paths: int = 32
    max_loss_se: float = 2.0
    draws: int = 256  # Monte Carlo draws of the scores inside the move
    draw_chunk: int | None = None  # draws per backward pass of the score features (memory)


@dataclass(frozen=True)
class MoveProposal:
    """The clusters of a move and the sequences of the subset it reassigns."""

    freed: int
    into: int
    merge_loss: float  # likelihood lost by the merge alone, per unit of time
    owner: np.ndarray  # most probable cluster of every sequence
    cuts: dict[int, tuple[np.ndarray, np.ndarray]]  # candidate: (its sequences, side of each)

    @property
    def merged(self) -> np.ndarray:
        """Owners once the freed cluster is merged into its absorber."""
        return np.where(self.owner == self.freed, self.into, self.owner)

    def affected(self, split: int) -> np.ndarray:
        """Sequences of the clusters that the move with this candidate changes."""
        return np.flatnonzero(np.isin(self.merged, [self.into, split]))

    def moved_owners(self, split: int) -> np.ndarray:
        """Owners after the move: one side of the cut stays, the other takes the freed slot."""
        paths, side = self.cuts[split]
        owners = self.merged.copy()
        owners[paths] = np.where(side, split, self.freed)
        return owners

    def cut_sizes(self, split: int) -> list[int]:
        side = self.cuts[split][1]
        return [int(side.sum()), int((~side).sum())]


class SplitMove:
    """Tries the move on the model of a trainer, with the optimizer steps of that trainer."""

    def __init__(self, trainer, config: MoveConfig) -> None:
        self.trainer, self.config = trainer, config
        self.model, self.optimizer = trainer.model, trainer.optimizer
        self.seed, self.path_batch = trainer.config.seed, trainer.config.path_batch
        self.validation = trainer.split.validation
        train = trainer.split.train
        picked = np.random.default_rng(stream_seed(self.seed, "move subset")).choice(
            len(train.sequences), min(len(train.sequences), config.subset), replace=False
        )
        self.subset = train.select(np.sort(picked))

    def due(self, check: int) -> bool:
        return check in self.config.checks

    def run(self, check: int) -> dict:
        """Try the move at the current state; the model is left moved or exactly as it was.
        Returns the record of the attempt for the training history."""
        started = time.perf_counter()
        score = self._score(self.subset)
        proposal = self._propose(score, check)
        info = dict(
            mass=np.round(score.probabilities.double().numpy().sum(0), 2).tolist(),
            freed=proposal.freed,
            into=proposal.into,
            merge_loss=proposal.merge_loss,
            before_nll=score.nll_per_exposure,
        )
        if not proposal.cuts:
            return dict(info, skipped="no cluster to split", seconds=time.perf_counter() - started)
        before, free_batches = self._snapshot(), self._free_batches(check)
        tried, best = {}, None
        for candidate in proposal.cuts:
            tried[candidate] = self._refit(proposal, candidate, True, before, free_batches)
            if best is None or tried[candidate] < tried[best[0]]:
                best = (candidate, self._snapshot())
        split, moved_state = best
        stay_nll = self._refit(proposal, split, False, before, free_batches)
        stay = self._score(self.validation)
        self._restore(moved_state)
        moved = self._score(self.validation)
        kept, gain, se = self._accepted(stay, moved, tried[split] - stay_nll)
        if not kept:
            self._restore(before)
        return dict(
            info,
            split=split,
            cut=proposal.cut_sizes(split),
            candidates={c: dict(nll=tried[c], cut=proposal.cut_sizes(c)) for c in proposal.cuts},
            stay_nll=stay_nll,
            move_nll=tried[split],
            stay_validation_nll=stay.nll_per_exposure,
            move_validation_nll=moved.nll_per_exposure,
            validation_gain=gain,
            validation_se=se,
            kept="move" if kept else "stay",
            seconds=time.perf_counter() - started,
        )

    # ------------------------------------------------------------------ the proposal

    def _score(self, partition) -> Evaluation:
        with self.model.evaluation_draws(self.config.draws):
            return evaluate(self.model, partition, self.path_batch)

    def _propose(self, score: Evaluation, check: int) -> MoveProposal:
        log_weights = torch.log_softmax(self.model.mixture_logits.detach().double().cpu(), -1)
        freed, into, loss = freed_cluster(score.cluster_scores, log_weights)
        owner = score.probabilities.double().numpy().argmax(1)
        cuts = self._cuts(owner, freed, check)
        return MoveProposal(freed, into, loss / self.subset.exposure, owner, cuts)

    def _cuts(self, owner: np.ndarray, freed: int, check: int) -> dict[int, tuple]:
        """For every cluster with enough own sequences except the freed one: (its sequences,
        the side of each in the 2-means cut of their score features)."""
        with self.model.evaluation_draws(self.config.draws):
            scores = score_features(
                self.model, self.subset.sequences, owner, self.path_batch, self.config.draw_chunk
            )
        features = normalized_groups(scores, self.model.n_marks)
        cuts = {}
        for k in range(self.model.n_clusters):
            paths = np.flatnonzero(owner == k)
            if k != freed and len(paths) >= self.config.min_split_paths:
                rng = np.random.default_rng(stream_seed(self.seed, "move cut", check, k))
                cuts[k] = (paths, two_group_cut(features[paths], rng))
        return cuts

    # ------------------------------------------------------------------ the refit

    def _snapshot(self) -> dict:
        return dict(
            model=copy.deepcopy(self.model.state_dict()),
            optimizer=copy.deepcopy(self.optimizer.state_dict()),
            streams=self.model.stream_state(),
        )

    def _restore(self, state: dict) -> None:
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        self.model.load_stream_state(state["streams"])

    def _free_batches(self, check: int) -> list[np.ndarray]:
        size, count = self.config.batch, len(self.subset.sequences)
        order = np.random.default_rng(stream_seed(self.seed, "move batches", check)).permutation(
            count
        )
        return [np.sort(order[start : start + size]) for start in range(0, count, size)]

    def _passes(self, batches: list[np.ndarray], count: float, responsibilities=None) -> None:
        """round(count * len(batches)) optimizer steps over the batches, in order, cyclically."""
        for i in range(max(1, round(count * len(batches)))):
            rows = batches[i % len(batches)]
            weights = None if responsibilities is None else responsibilities[rows]
            self.trainer.step(self.subset.select(rows), weights)

    def _refit(self, proposal: MoveProposal, split: int, move: bool, before, free_batches) -> float:
        """From the state before the move: refit the clusters the move changes (or, without the
        move, the same sequences at their own clusters); the subset NLL after it."""
        config, model = self.config, self.model
        self._restore(before)
        owners = proposal.owner
        if move:
            model.merge_and_split(proposal.freed, proposal.into, split)
            for parameter in (model.mixture_logits, *model.cluster_parameters()):
                self.optimizer.state.pop(parameter, None)  # the moments of Adam start anew
            owners = proposal.moved_owners(split)
        affected = proposal.affected(split)
        one_hot = torch.zeros(len(self.subset.sequences), model.n_clusters)
        one_hot[torch.as_tensor(affected), torch.as_tensor(owners[affected])] = 1.0
        fixed_batches = [
            affected[start : start + config.batch]
            for start in range(0, len(affected), config.batch)
        ]
        network = list(model.network.parameters())
        with frozen([*network, model.mixture_logits]):
            self._passes(fixed_batches, config.fixed_passes, one_hot)
        with frozen(network):
            self._passes(free_batches, config.free_passes)
        return self._score(self.subset).nll_per_exposure

    def _accepted(self, stay: Evaluation, moved: Evaluation, subset_change: float):
        """(kept, validation gain, its standard error). The move is kept if it gains on
        validation, or if it gains on the subset it was fitted on and validation is not worse by
        more than `max_loss_se` paired standard errors."""
        difference = (moved.log_likelihood.double() - stay.log_likelihood.double()).numpy()
        exposure = self.validation.exposure
        gain = float(difference.sum() / exposure)
        se = float(np.sqrt(len(difference)) * difference.std(ddof=1) / exposure)
        kept = gain > 0.0 or (subset_change < 0.0 and gain > -self.config.max_loss_se * se)
        return kept, gain, se
