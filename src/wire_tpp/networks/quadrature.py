"""Quadrature rules for the compensator: points inside every inter-event interval."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from wire_tpp.seeds import stream_seed


@dataclass(frozen=True)
class IntegrationPoints:
    """Times since the left end of every interval (R, n) and their weights (R, n)."""

    elapsed: Tensor
    weights: Tensor


class IntegrationRule(ABC):
    """`draw` is the position of the random stream of a rule; a fixed rule stays at 0."""

    draw = 0

    @abstractmethod
    def points(self, lengths: Tensor) -> IntegrationPoints:
        """Points of the intervals of the given lengths (R,)."""


class GaussLegendre(IntegrationRule):
    """n Gauss-Legendre nodes in x on [0, 1] with t = length * x^power.

    power = 1 is the plain rule. power = 2 grades the nodes towards the interval start, where the
    intensity of a trained network has its sharp peak right after an event: 16 graded nodes stay
    within 5e-5 nats per unit time of a 128-node reference on the real data.
    """

    def __init__(self, nodes: int, power: int = 1) -> None:
        x, w = np.polynomial.legendre.leggauss(nodes)
        x, w = (x + 1.0) / 2.0, w / 2.0
        self.unit_points = x**power
        self.unit_weights = power * x ** (power - 1) * w if power > 1 else w
        self._on_device = {}

    def _unit(self, like: Tensor) -> tuple[Tensor, Tensor]:
        key = (like.device, like.dtype)
        if key not in self._on_device:
            self._on_device[key] = tuple(
                torch.as_tensor(values, device=like.device, dtype=like.dtype)
                for values in (self.unit_points, self.unit_weights)
            )
        return self._on_device[key]

    def points(self, lengths: Tensor) -> IntegrationPoints:
        nodes, weights = self._unit(lengths)
        return IntegrationPoints(lengths[:, None] * nodes[None], lengths[:, None] * weights[None])


class StratifiedUniform(IntegrationRule):
    """One fresh uniform point in each of `strata` equal parts of every interval: unbiased, and
    never the same locations twice, so an intensity cannot hide between fixed nodes."""

    def __init__(self, strata: int, seed: int) -> None:
        self.strata, self.seed, self.draw = strata, seed, 0

    def points(self, lengths: Tensor) -> IntegrationPoints:
        generator = torch.Generator(device=lengths.device)
        generator.manual_seed(stream_seed(self.seed, "quadrature", self.draw))
        self.draw += 1
        offsets = torch.arange(self.strata, device=lengths.device, dtype=lengths.dtype)
        uniform = torch.rand(
            len(lengths),
            self.strata,
            generator=generator,
            device=lengths.device,
            dtype=lengths.dtype,
        )
        unit = (offsets[None] + uniform) / self.strata
        weights = lengths[:, None].expand(-1, self.strata) / self.strata
        return IntegrationPoints(lengths[:, None] * unit, weights)


class CompensatorQuadrature:
    """The rules of one network: for training steps, for validation during training, and the
    precise rule of the final evaluation of the selected state."""

    def __init__(
        self, training: IntegrationRule, validation: IntegrationRule, final: IntegrationRule
    ) -> None:
        self.training, self.validation, self.final = training, validation, final
        self._final = False

    @contextmanager
    def final_evaluation(self):
        self._final = True
        try:
            yield
        finally:
            self._final = False

    def points(self, lengths: Tensor, training: bool) -> IntegrationPoints:
        if training:
            return self.training.points(lengths)
        return (self.final if self._final else self.validation).points(lengths)


def graded_quadrature() -> CompensatorQuadrature:
    """The mixing model: graded GL16 in training and validation, GL64 in the final evaluation."""
    graded = GaussLegendre(16, power=2)
    return CompensatorQuadrature(graded, graded, GaussLegendre(64))


def stratified_quadrature(seed: int) -> CompensatorQuadrature:
    """Networks without clusters: stratified points in training, GL64 in every evaluation."""
    precise = GaussLegendre(64)
    return CompensatorQuadrature(StratifiedUniform(32, seed), precise, precise)
