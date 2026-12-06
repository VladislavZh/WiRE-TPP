"""COTIC: continuous-time convolutions over the event history (Zhuzhel et al., 2023)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from wire_tpp.data import EventSequence
from wire_tpp.networks.base import IntensityNetwork, OutputResizer
from wire_tpp.networks.quadrature import CompensatorQuadrature


class ContinuousConv1d(nn.Module):
    """Causal convolution over the last `kernel_size` events with a kernel linear in time."""

    def __init__(
        self, kernel_size: int, input_channels: int, output_channels: int, dilation: int
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.output_channels = output_channels
        self.dilation = dilation
        self.padding = (kernel_size - 1) * dilation
        preparation = torch.eye(kernel_size).unsqueeze(1).repeat(2 * output_channels + 1, 1, 1)
        self.register_buffer("preparation_kernel", preparation)
        self.time_weight = nn.Linear(input_channels, output_channels, bias=False)
        self.time_bias = nn.Parameter(
            torch.full((input_channels, output_channels), 1.0 / output_channels)
        )
        self.skip = nn.Linear(input_channels, output_channels)
        self.normalization = nn.LayerNorm(output_channels)

    def _history_windows(self, times: Tensor, features: Tensor) -> tuple[Tensor, Tensor]:
        """Time lags (N, kernel, P) and features (N, kernel, P, 2 * channels) of the window."""
        values = torch.cat((times.unsqueeze(-1), features), dim=-1)
        prepared = F.conv1d(
            values.transpose(1, 2),
            self.preparation_kernel,
            padding=self.padding,
            dilation=self.dilation,
            groups=2 * self.output_channels + 1,
        )
        if self.padding:
            prepared = prepared[:, :, : -self.padding]
        prepared = prepared.reshape(
            times.shape[0], 2 * self.output_channels + 1, self.kernel_size, times.shape[1]
        )
        history_times = prepared[:, 0]
        history_features = prepared[:, 1:].permute(0, 2, 3, 1)
        return times.unsqueeze(1) - history_times, history_features

    def forward(self, times: Tensor, features: Tensor, valid: Tensor) -> Tensor:
        slopes = self.time_weight(features)
        intercepts = features @ self.time_bias
        elapsed, windows = self._history_windows(times, torch.cat((slopes, intercepts), dim=-1))
        elapsed = elapsed / self.dilation - 1.0
        slope_windows = windows[..., : self.output_channels]
        intercept_windows = windows[..., self.output_channels :]
        output = (elapsed.unsqueeze(-1) * slope_windows + intercept_windows).sum(dim=1)
        output = output + self.skip(features)
        output[valid] = self.normalization(output[valid])
        return output


class CoticEncoder(nn.Module):
    """Map padded marked histories to one state after every event."""

    def __init__(
        self,
        n_marks: int,
        input_channels: int,
        hidden_size: int,
        layers: int,
        kernel_size: int,
        dilation_factor: float,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(n_marks + 1, input_channels, padding_idx=0)
        input_sizes = [input_channels] + [hidden_size] * (layers - 1)
        dilations = [int(dilation_factor**index) for index in range(layers)]
        self.layers = nn.ModuleList(
            ContinuousConv1d(kernel_size, width, hidden_size, dilation)
            for width, dilation in zip(input_sizes, dilations)
        )

    def forward(self, times: Tensor, event_types: Tensor, valid: Tensor) -> Tensor:
        states = self.embedding(event_types)
        for convolution in self.layers:
            states = torch.nn.functional.leaky_relu(
                convolution(times, states, valid), negative_slope=0.1
            )
        return states


class CoticIntensityHead(nn.Module):
    """Intensities from a history state and the time since the last event."""

    def __init__(self, hidden_size: int, outputs: int, initial_scale: float) -> None:
        super().__init__()
        self.time_slope = nn.Linear(hidden_size, hidden_size, bias=False)
        self.time_bias = nn.Parameter(torch.full((hidden_size, hidden_size), 1.0 / hidden_size))
        self.output = nn.Linear(hidden_size, outputs)
        self.log_scale = nn.Parameter(torch.full((outputs,), math.log(initial_scale)))

    def forward(self, states: Tensor, elapsed: Tensor) -> Tensor:
        hidden = torch.nn.functional.leaky_relu(
            elapsed[..., None] * self.time_slope(states) + states @ self.time_bias,
            negative_slope=0.1,
        )
        return torch.nn.functional.softplus(self.output(hidden)) * self.log_scale.exp()


@dataclass(frozen=True)
class CoticConfig:
    input_channels: int = 192
    hidden_size: int = 512
    layers: int = 8
    kernel_size: int = 3
    dilation_factor: float = 1.29


class CoticNetwork(IntensityNetwork):
    """Convolutional encoder over the real events and a head with one output per event type.

    The first event is scored from a zero state; every later event and interval uses the encoder
    state after the previous event.
    """

    def __init__(
        self, n_marks: int, config: CoticConfig, quadrature: CompensatorQuadrature, seed: int
    ) -> None:
        super().__init__(n_marks, n_marks, quadrature)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.encoder = CoticEncoder(
                n_marks,
                config.input_channels,
                config.hidden_size,
                config.layers,
                config.kernel_size,
                config.dilation_factor,
            )
            self.intensity_head = CoticIntensityHead(config.hidden_size, n_marks, n_marks)

    def history_states(self, sequences: tuple[EventSequence, ...]) -> Tensor:
        shape = (len(sequences), max(item.count for item in sequences))
        times = torch.zeros(shape, device=self.device, dtype=self.dtype)
        marks = torch.zeros(shape, device=self.device, dtype=torch.long)
        valid = torch.zeros(shape, device=self.device, dtype=torch.bool)
        for path, item in enumerate(sequences):
            times[path, : item.count] = torch.as_tensor(
                item.times, device=self.device, dtype=self.dtype
            )
            marks[path, : item.count] = torch.as_tensor(
                item.marks, device=self.device, dtype=torch.long
            )
            valid[path, : item.count] = True
        types = torch.where(valid, marks + 1, torch.zeros_like(marks))
        encoded = self.encoder(times, types, valid)
        zero = encoded.new_zeros(encoded.shape[0], 1, encoded.shape[2])
        return torch.cat((zero, encoded), dim=1)

    def intensities(self, states: Tensor, elapsed: Tensor, times: Tensor) -> Tensor:
        return self.intensity_head(states, elapsed).clamp_min(1e-10)

    def resize_outputs(self, count: int, noise: float, seed: int) -> None:
        resizer = OutputResizer(self.outputs, count, noise, seed)
        head = self.intensity_head
        head.output = resizer.linear(head.output)
        head.log_scale = nn.Parameter(resizer.repeated(head.log_scale).clone())
        self.outputs = count

    def time_scalars(self) -> list[nn.Parameter]:
        return []
