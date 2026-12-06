"""Settings of the runs of the paper, by dataset, encoder and model, and the assembly of a run."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from wire_tpp.checkpoint import Checkpoint
from wire_tpp.data import EventDataModule
from wire_tpp.logger import RunLogger
from wire_tpp.model import OptimizerConfig, PlainTPP, WireTPP
from wire_tpp.networks import create_network, create_prototype_network
from wire_tpp.networks.quadrature import graded_quadrature, stratified_quadrature
from wire_tpp.split_move import MoveConfig
from wire_tpp.trainer import TrainConfig, Trainer

MODELS = ("full", "no_matrix", "none", "plain")
HETEROGENEOUS = "wishart_proto_K4_C5"
TIME_SCALAR_LR = 1e-2
PLAIN_PATH_BATCH = 8
SYNTHETIC_MARKS = 5


@dataclass(frozen=True)
class Task:
    """The budget of a dataset in optimizer steps on batches of 32 sequences, the number of
    clusters, and what bounds memory: `path_batch` sequences in the model at a time, the draw
    budget of a call, the draws per backward pass inside the merge-and-split move."""

    steps: int
    validate_every: int
    path_batch: int
    clusters: int = 5
    draw_budget: float | None = None
    move_draw_chunk: int | None = None


# 30 epochs with a validation after each
SYNTHETIC = {
    "K5_C5": Task(1500, 50, 32),
    "sin_K5_C5": Task(1500, 50, 8),
    "trunc_K5_C5": Task(1500, 50, 32),
    HETEROGENEOUS: Task(1200, 40, 8, clusters=4),
}
# 21, 41 and 35 epochs; a validation every 8192, 4096 and 4096 training sequences
REAL = {
    "retweet": Task(15360, 256, 32, move_draw_chunk=64),
    "amazon": Task(7680, 128, 16, draw_budget=1e8),
    "so": Task(5760, 128, 8, draw_budget=1e8, move_draw_chunk=32),
}


@dataclass(frozen=True)
class RunSettings:
    """One run. `model` is the mixture with all random effects ('full'), without the mixing
    matrix ('no_matrix'), without random effects ('none'), or the network without clusters
    ('plain'). `prototypes` None is one network output per event type."""

    dataset: str
    seed: int
    backbone: str
    model: str
    steps: int
    validate_every: int
    path_batch: int
    clusters: int = 1
    prototypes: int | None = None
    draw_budget: float | None = None
    move_draw_chunk: int | None = None
    time_scalar_lr: float | None = None


def paper_settings(dataset: str, seed: int, backbone: str, model: str = "full") -> RunSettings:
    """The settings the paper trains this model with."""
    if model not in MODELS:
        raise ValueError(f"unknown model: {model}")
    task = REAL[dataset] if dataset in REAL else SYNTHETIC[dataset]
    budget = dict(steps=task.steps, validate_every=task.validate_every)
    if model == "plain":
        if dataset not in REAL:
            raise ValueError("networks without clusters are trained on the real data only")
        return RunSettings(dataset, seed, backbone, model, path_batch=PLAIN_PATH_BATCH, **budget)
    prototypes = None
    if model == "none" and dataset in SYNTHETIC:
        # without random effects every type of every cluster may take a prototype of its own
        prototypes = task.clusters * SYNTHETIC_MARKS
    return RunSettings(
        dataset,
        seed,
        backbone,
        model,
        # COTIC states of the long Retweet sequences need the smaller batch
        path_batch=16 if (dataset, backbone) == ("retweet", "cotic") else task.path_batch,
        clusters=task.clusters,
        prototypes=prototypes,
        draw_budget=task.draw_budget,
        move_draw_chunk=task.move_draw_chunk,
        # the time scalars of a transformer output reach the fast decays of this task only at
        # their own, larger rate
        time_scalar_lr=TIME_SCALAR_LR if (dataset, backbone) == (HETEROGENEOUS, "rothp") else None,
        **budget,
    )


def build_trainer(settings: RunSettings, data_root: Path, output: Path, device="cuda") -> Trainer:
    """Data, model, optimizer, logger and checkpoint of a run, ready to `fit()`."""
    plain = settings.model == "plain"
    data = EventDataModule(data_root).prepare(settings.dataset, settings.clusters)
    if plain:
        quadrature = stratified_quadrature(settings.seed)
        network = create_network(settings.backbone, data.n_marks, quadrature, settings.seed)
        model = PlainTPP(network)
    else:
        network = create_prototype_network(
            settings.backbone,
            data.n_marks,
            settings.prototypes or data.n_marks,
            graded_quadrature(),
            settings.seed,
        )
        model = WireTPP(
            network, settings.clusters, settings.seed, settings.model, settings.draw_budget
        )
    model.to(device)
    return Trainer(
        model,
        model.configure_optimizer(OptimizerConfig(time_scalar_lr=settings.time_scalar_lr)),
        data.split,
        TrainConfig(settings.steps, settings.validate_every, settings.seed, settings.path_batch),
        RunLogger(output),
        Checkpoint(Path(output) / "active.pt", asdict(settings)),
        None if plain else MoveConfig(draw_chunk=settings.move_draw_chunk),
    )
