"""Training: epochs over the training sequences, a validation every few optimizer steps."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from wire_tpp.checkpoint import Checkpoint
from wire_tpp.data import DatasetPartition, DatasetSplit
from wire_tpp.evaluation import evaluate
from wire_tpp.logger import RunLogger
from wire_tpp.seeds import stream_seed
from wire_tpp.split_move import MoveConfig, SplitMove


@dataclass(frozen=True)
class TrainConfig:
    """`steps` optimizer steps on batches of `batch_size` sequences, with a validation every
    `validate_every` steps. `path_batch` sequences go through the model at a time: it bounds
    memory and fixes the batches of the evaluation, not the gradient."""

    steps: int
    validate_every: int
    seed: int
    path_batch: int
    batch_size: int = 32
    gradient_clip: float = 500.0

    def __post_init__(self) -> None:
        if self.steps % self.validate_every:
            raise ValueError("the last step must be a validation step")


class Trainer:
    """Maximizes the marginal log-likelihood sum_i log sum_k pi_k p_k(X_i) per unit of time.

    An epoch is one pass over the training sequences in a fresh random order. At every
    validation the state of least validation NLL so far is kept; the test is read once, for
    that state, after training. Works for the mixture and for a network without clusters alike.
    """

    def __init__(
        self,
        model,
        optimizer: torch.optim.Optimizer,
        split: DatasetSplit,
        config: TrainConfig,
        logger: RunLogger,
        checkpoint: Checkpoint,
        move_config: MoveConfig | None = None,
    ) -> None:
        self.model, self.optimizer, self.split, self.config = model, optimizer, split, config
        self.logger, self.checkpoint = logger, checkpoint
        self.move = SplitMove(self, move_config) if move_config is not None else None
        self.steps_per_epoch = len(split.train.sequences) // config.batch_size
        self.epochs = math.ceil(config.steps / self.steps_per_epoch)
        self.steps = 0
        self.history: list[dict] = []
        self.best: dict | None = None  # step, validation NLL and model state of the selection
        self.losses: list[float] = []  # of the steps since the last validation
        self.clock = time.perf_counter()

    def fit(self) -> dict:
        """Train, or continue an interrupted run, unless the run is finished; its result."""
        if self.logger.result() is None:
            self.restore()
            if not self.history:
                self.validate()  # the untrained model takes part in the selection
            for epoch in range(self.steps // self.steps_per_epoch, self.epochs):
                for indices in self.epoch_batches(epoch)[self.steps % self.steps_per_epoch :]:
                    if self.steps == self.config.steps:
                        break
                    self.losses.append(self.step(self.split.train.select(indices)))
                    self.steps += 1
                    if self.steps % self.config.validate_every == 0:
                        self.validate()
            self.finish()
        return self.logger.result()

    def epoch_batches(self, epoch: int) -> list[np.ndarray]:
        """Indices of the training sequences in the random order of the epoch, cut into full
        batches (the remainder of the order is left out of this epoch)."""
        size, count = self.config.batch_size, len(self.split.train.sequences)
        order = np.random.default_rng(stream_seed(self.config.seed, "epoch", epoch)).permutation(
            count
        )
        return [order[i * size : (i + 1) * size] for i in range(self.steps_per_epoch)]

    def step(self, batch: DatasetPartition, responsibilities: Tensor | None = None) -> float:
        """One optimizer step on a batch: forward, backward, Adam. Returns the loss.

        The loss is the negative marginal log-likelihood of the batch per unit of its time.
        With `responsibilities` r_ik (rows aligned with the batch) it is the expected
        complete-data log-likelihood sum_ik r_ik (log pi_k + log p_k(X_i)) instead: the partial
        EM of the merge-and-split move.
        """
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for start in range(0, len(batch.sequences), self.config.path_batch):
            part = slice(start, start + self.config.path_batch)
            logits = self.model(batch.sequences[part]) + self.model.log_weights()[None]
            if responsibilities is None:
                log_likelihood = torch.logsumexp(logits, dim=1).sum()
            else:
                log_likelihood = (responsibilities[part].to(logits) * logits).sum()
            loss = -log_likelihood / batch.exposure
            loss.backward()  # the gradients of the parts accumulate
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.gradient_clip, error_if_nonfinite=True
        )
        self.optimizer.step()
        self.model.project()
        return total

    def validate(self) -> None:
        """Validation of the current state. Before it, the merge-and-split move if one is due;
        after it, the selection, the log and the checkpoint."""
        check = self.steps // self.config.validate_every
        row = dict(
            step=self.steps,
            epoch=self.steps / self.steps_per_epoch,
            train_nll=float(np.mean(self.losses)) if self.losses else None,
        )
        if self.move is not None and self.move.due(check):
            row["split_move"] = self.move.run(check)
        validation = self.split.validation
        score = evaluate(self.model, validation, self.config.path_batch)
        if self.best is None or score.nll_per_exposure < self.best["nll"]:
            state = {
                name: value.detach().cpu().clone()
                for name, value in self.model.state_dict().items()
            }
            self.best = dict(step=self.steps, nll=score.nll_per_exposure, model=state)
        row.update(score.summary(), best_step=self.best["step"])
        row.update(score.cluster_table(validation.labels), **self.model.summary())
        row["seconds"] = time.perf_counter() - self.clock
        self.history.append(row)
        self.logger.validation(self.history, score, validation)
        self.checkpoint.save(
            model=self.model.state_dict(),
            optimizer=self.optimizer.state_dict(),
            streams=self.model.stream_state(),
            steps=self.steps,
            history=self.history,
            best=self.best,
        )
        self.losses, self.clock = [], time.perf_counter()

    def restore(self) -> None:
        """Continue from the checkpoint of the last validation, if there is one."""
        saved = self.checkpoint.load()
        if saved is None:
            return
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.model.load_stream_state(saved["streams"])
        self.steps, self.history, self.best = saved["steps"], saved["history"], saved["best"]

    def finish(self) -> None:
        """The selected state on validation and test, with the precise evaluation."""
        self.model.load_state_dict(self.best["model"])
        result = dict(
            settings=self.checkpoint.settings,
            best_step=self.best["step"],
            selection_validation_nll=self.best["nll"],
            completed_steps=self.steps,
            training_seconds=sum(row["seconds"] for row in self.history),
        )
        with self.model.final_evaluation():
            for name in ("validation", "test"):
                partition = getattr(self.split, name)
                score = evaluate(self.model, partition, self.config.path_batch)
                extras = self.model.selected_extras(partition.sequences)
                self.logger.selected(name, score, partition, extras)
                result[name] = dict(score.summary(), **score.cluster_table(partition.labels))
        weights = self.model.log_weights().detach().cpu().exp()
        result["mixture_weights"] = weights.tolist()
        result["effective_k"] = float(torch.exp(-torch.special.xlogy(weights, weights).sum()))
        self.checkpoint.save_selected(self.best)
        self.logger.finish(result)
