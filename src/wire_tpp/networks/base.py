"""What the model needs from an intensity network: its outputs at the events and at the
quadrature points of every sequence."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import torch
from torch import Tensor, nn

from wire_tpp.data import EventSequence
from wire_tpp.networks.quadrature import CompensatorQuadrature


@dataclass
class TPPTrace:
    """Rows of a batch of sequences, grouped by sequence and in time order.

    `event_rates` (E, O) are the O network outputs at every event, `integral_rates` (R, O) at the
    quadrature points of the inter-event intervals, with weights `integral_weights` (R,).
    """

    n_paths: int
    event_times: Tensor
    event_marks: Tensor
    event_paths: Tensor
    event_rates: Tensor
    integral_weights: Tensor
    integral_paths: Tensor
    integral_rates: Tensor


class IntensityNetwork(nn.Module, ABC):
    """A history model with `outputs` non-negative intensity functions between events.

    The likelihood sees the network only through its trace, so any architecture that maps a
    history state and the time since the last event to intensities can stand here.
    """

    def __init__(self, n_marks: int, outputs: int, quadrature: CompensatorQuadrature) -> None:
        super().__init__()
        self.n_marks, self.outputs, self.quadrature = n_marks, outputs, quadrature

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    @abstractmethod
    def history_states(self, sequences: tuple[EventSequence, ...]) -> Tensor:
        """States (N, 1 + longest count, width): state i is the history before event i."""

    @abstractmethod
    def intensities(self, states: Tensor, elapsed: Tensor, times: Tensor) -> Tensor:
        """Outputs (..., O) at `elapsed` after the last event, at absolute `times`."""

    @abstractmethod
    def resize_outputs(self, count: int, noise: float, seed: int) -> None:
        """Replace the outputs by `count` of them: output l starts as output l mod O of copy
        l // O, the copies spread by seeded simplex noise of relative size `noise`."""

    @abstractmethod
    def time_scalars(self) -> list[nn.Parameter]:
        """Scalars that alone set the time shape of an output between events (may be empty)."""

    def _event_rows(self, sequences, states):
        """Every event of a group of simultaneous events is scored by the state before the group
        and the time since the previous distinct event time: a narrow intensity spike right
        after an event must not earn likelihood on tied (discretized) times."""
        times, marks, paths, histories, elapsed = [], [], [], [], []
        for path, item in enumerate(sequences):
            group_start, group_time, previous_distinct, last = 0, None, 0.0, 0.0
            for index, (time, mark) in enumerate(zip(item.times, item.marks)):
                time = float(time)
                if group_time is None or time != group_time:
                    group_start, group_time, previous_distinct = index, time, last
                times.append(time)
                marks.append(int(mark))
                paths.append(path)
                histories.append(group_start)
                elapsed.append(time - previous_distinct)
                last = time
        path_index = torch.tensor(paths, device=self.device, dtype=torch.long)
        history_index = torch.tensor(histories, device=self.device, dtype=torch.long)
        elapsed = torch.tensor(elapsed, device=self.device, dtype=self.dtype)
        times = torch.tensor(times, device=self.device, dtype=self.dtype)
        rates = self.intensities(states[path_index, history_index], elapsed, times)
        marks = torch.tensor(marks, device=self.device, dtype=torch.long)
        return times, marks, path_index, rates

    def _integral_rows(self, sequences, states):
        starts, stops, paths, histories = [], [], [], []
        for path, item in enumerate(sequences):
            boundaries = np.concatenate(([0.0], item.times, [item.horizon]))
            for history, (start, stop) in enumerate(pairwise(boundaries)):
                if stop > start:
                    starts.append(float(start))
                    stops.append(float(stop))
                    paths.append(path)
                    histories.append(history)
        start = torch.tensor(starts, device=self.device, dtype=self.dtype)
        stop = torch.tensor(stops, device=self.device, dtype=self.dtype)
        path_index = torch.tensor(paths, device=self.device, dtype=torch.long)
        history_index = torch.tensor(histories, device=self.device, dtype=torch.long)
        points = self.quadrature.points(stop - start, self.training)
        nodes = points.elapsed.shape[1]
        interval_states = states[path_index, history_index][:, None].expand(-1, nodes, -1)
        rates = self.intensities(interval_states, points.elapsed, start[:, None] + points.elapsed)
        return (
            points.weights.reshape(-1),
            path_index[:, None].expand(-1, nodes).reshape(-1),
            rates.reshape(-1, self.outputs),
        )

    def forward(self, sequences: tuple[EventSequence, ...]) -> TPPTrace:
        if not sequences:
            raise ValueError("a trace needs at least one sequence")
        states = self.history_states(sequences)
        times, marks, event_paths, event_rates = self._event_rows(sequences, states)
        weights, integral_paths, integral_rates = self._integral_rows(sequences, states)
        return TPPTrace(
            n_paths=len(sequences),
            event_times=times,
            event_marks=marks,
            event_paths=event_paths,
            event_rates=event_rates,
            integral_weights=weights,
            integral_paths=integral_paths,
            integral_rates=integral_rates,
        )


def repeat_with_simplex_noise(
    values: Tensor, repeats: int, noise: float, generator: torch.Generator
) -> Tensor:
    """`repeats` copies of `values` stacked along the first dimension, displaced to the vertices
    of a centered regular simplex of relative RMS size `noise` in a random subspace."""
    base = values.detach()
    copies = base.unsqueeze(0).repeat((repeats,) + (1,) * base.ndim)
    if repeats == 1 or noise == 0.0:
        return copies.flatten(0, 1)
    dimensions = base.numel()
    if dimensions < repeats - 1:
        raise ValueError("too few coordinates for a simplex of the copies")
    random = torch.randn(
        dimensions, repeats - 1, device=base.device, dtype=base.dtype, generator=generator
    )
    basis = torch.linalg.qr(random, mode="reduced").Q
    simplex = base.new_zeros((repeats, repeats - 1))
    for column in range(repeats - 1):
        scale = ((column + 1) * (column + 2)) ** (-0.5)
        simplex[: column + 1, column] = scale
        simplex[column + 1, column] = -(column + 1) * scale
    simplex *= (repeats / (repeats - 1)) ** 0.5
    directions = simplex @ basis.T
    relative_scale = noise * base.square().mean().sqrt() * dimensions**0.5
    perturbations = (directions * relative_scale).reshape_as(copies)
    return (copies + perturbations).flatten(0, 1)


class OutputResizer:
    """Builds the resized output parameters of one network in a fixed order of noise draws."""

    def __init__(self, old_count: int, new_count: int, noise: float, seed: int) -> None:
        self.count, self.noise = new_count, noise
        self.copies = -(-new_count // old_count)
        self.generator = torch.Generator().manual_seed(seed)

    def noisy(self, values: Tensor) -> Tensor:
        """Copies with simplex noise, cut to the new count of leading rows."""
        return repeat_with_simplex_noise(values, self.copies, self.noise, self.generator)[
            : self.count
        ]

    def repeated(self, values: Tensor) -> Tensor:
        """Plain copies, cut to the new count."""
        return values.detach().repeat(self.copies)[: self.count]

    def linear(self, layer: nn.Linear) -> nn.Linear:
        resized = nn.Linear(
            layer.in_features, self.count, device=layer.weight.device, dtype=layer.weight.dtype
        )
        with torch.no_grad():
            resized.weight.copy_(self.noisy(layer.weight))
            resized.bias.copy_(self.noisy(layer.bias))
        return resized
