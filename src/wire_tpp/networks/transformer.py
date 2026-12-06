"""Transformer networks: RoTHP (rotary attention over event times) and THP."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from wire_tpp.data import EventSequence
from wire_tpp.networks.base import IntensityNetwork, OutputResizer
from wire_tpp.networks.quadrature import CompensatorQuadrature

ROTARY_BASE = 10000.0


def rotate(values: Tensor, times: Tensor) -> Tensor:
    """Rotate consecutive coordinate pairs of values (B, H, L, D) by times (B, L): pair m turns
    by the angle t * ROTARY_BASE^(-2m / D), so attention scores depend on time differences."""
    width = values.shape[-1]
    frequencies = ROTARY_BASE ** (
        -torch.arange(0, width, 2, device=values.device, dtype=values.dtype) / width
    )
    angles = times[:, None, :, None] * frequencies
    cos, sin = angles.cos(), angles.sin()
    even, odd = values[..., 0::2], values[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)


class CausalAttention(nn.Module):
    """Multi-head attention over the past with an output projection and a post-norm residual.

    With `rotary` the queries and keys are rotated by their event times (RoTHP).
    """

    def __init__(self, width: int, heads: int, key_width: int, rotary: bool) -> None:
        super().__init__()
        self.heads, self.key_width, self.rotary = heads, key_width, rotary
        self.query = nn.Linear(width, heads * key_width, bias=False)
        self.key = nn.Linear(width, heads * key_width, bias=False)
        self.value = nn.Linear(width, heads * key_width, bias=False)
        self.output = nn.Linear(heads * key_width, width)
        for layer in (self.query, self.key, self.value, self.output):
            nn.init.xavier_uniform_(layer.weight)
        self.norm = nn.LayerNorm(width, eps=1e-06)

    def forward(self, inputs: Tensor, times: Tensor, forbidden: Tensor) -> Tensor:
        batch, length, _ = inputs.shape
        query, key, value = (
            layer(inputs).reshape(batch, length, self.heads, self.key_width).transpose(1, 2)
            for layer in (self.query, self.key, self.value)
        )
        if self.rotary:
            query, key = rotate(query, times), rotate(key, times)
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=(~forbidden)[:, None]
        )
        merged = attended.transpose(1, 2).reshape(batch, length, self.heads * self.key_width)
        return self.norm(inputs + self.output(merged))


class EncoderLayer(nn.Module):
    """Attention block and GELU feed-forward block, each with a post-norm residual."""

    def __init__(self, width: int, heads: int, key_width: int, inner: int, rotary: bool) -> None:
        super().__init__()
        self.attention = CausalAttention(width, heads, key_width, rotary)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width)
        )
        self.norm = nn.LayerNorm(width, eps=1e-06)

    def forward(self, inputs: Tensor, times: Tensor, valid: Tensor, forbidden: Tensor) -> Tensor:
        mask = valid[..., None]
        states = self.attention(inputs, times, forbidden) * mask
        return self.norm(states + self.feed_forward(states)) * mask


def causal_mask(valid: Tensor) -> Tensor:
    """(B, L, L) True where position i must not attend to j: the future and the padding."""
    length = valid.shape[1]
    future = torch.ones(length, length, device=valid.device, dtype=torch.bool).triu(1)
    return future[None] | (~valid)[:, None, :]


def bos_histories(
    sequences: tuple[EventSequence, ...], n_marks: int, device, dtype
) -> tuple[Tensor, Tensor, Tensor]:
    """Padded times, types and validity (N, 1 + longest count): BOS has type `n_marks`, padding
    `n_marks + 1`."""
    shape = (len(sequences), max(item.count for item in sequences) + 1)
    times = torch.zeros(shape, device=device, dtype=dtype)
    types = torch.full(shape, n_marks + 1, device=device, dtype=torch.long)
    valid = torch.zeros(shape, device=device, dtype=torch.bool)
    types[:, 0], valid[:, 0] = n_marks, True
    for path, item in enumerate(sequences):
        stop = item.count + 1
        times[path, 1:stop] = torch.as_tensor(item.times, device=device, dtype=dtype)
        types[path, 1:stop] = torch.as_tensor(item.marks, device=device)
        valid[path, 1:stop] = True
    return times, types, valid


class RoTHPEncoder(nn.Module):
    """Event embeddings and rotary causal attention: time enters only through the rotations."""

    def __init__(
        self, n_marks: int, width: int, layers: int, heads: int, key_width: int, inner: int
    ) -> None:
        super().__init__()
        self.event_emb = nn.Embedding(n_marks + 2, width, padding_idx=n_marks + 1)
        self.layers = nn.ModuleList(
            EncoderLayer(width, heads, key_width, inner, rotary=True) for _ in range(layers)
        )

    def forward(self, times: Tensor, types: Tensor, valid: Tensor) -> Tensor:
        forbidden = causal_mask(valid)
        times = times.masked_fill(~valid, 0)
        states = self.event_emb(types)
        for layer in self.layers:
            states = layer(states, times, valid, forbidden)
        return states


class THPEncoder(nn.Module):
    """The THP encoder: sinusoidal temporal encodings added before every attention layer."""

    def __init__(self, n_marks: int, width: int, layers: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("THP needs a width divisible by its number of heads")
        self.event_emb = nn.Embedding(n_marks + 2, width, padding_idx=n_marks + 1)
        exponent = 2 * (torch.arange(width) // 2) / width
        self.register_buffer("position_vec", 10000.0**exponent)
        self.layers = nn.ModuleList(
            EncoderLayer(width, heads, width // heads, 4 * width, rotary=False)
            for _ in range(layers)
        )

    def forward(self, times: Tensor, types: Tensor, valid: Tensor) -> Tensor:
        phase = times.masked_fill(~valid, 0)[..., None] / self.position_vec
        temporal = torch.empty_like(phase)
        temporal[..., 0::2] = phase[..., 0::2].sin()
        temporal[..., 1::2] = phase[..., 1::2].cos()
        temporal = temporal * valid[..., None]
        forbidden = causal_mask(valid)
        states = self.event_emb(types)
        for layer in self.layers:
            states = layer(states + temporal, times, valid, forbidden)
        return states


class ScaledSoftplus(nn.Module):
    """softplus with a learned sharpness per output."""

    def __init__(self, outputs: int) -> None:
        super().__init__()
        self.log_beta = nn.Parameter(torch.zeros(outputs))

    def forward(self, logits: Tensor) -> Tensor:
        beta = self.log_beta.exp()
        return F.softplus(beta * logits, threshold=20.0) / beta


class TransformerNetwork(IntensityNetwork):
    """lambda_o(t) = softplus_beta_o(w_o^T h(t_j) + b_o + decay_o * s(t)), t after event j.

    Subclasses give the encoder and the time argument s(t).
    """

    def __init__(
        self, n_marks: int, width: int, quadrature: CompensatorQuadrature, seed: int, encoder
    ) -> None:
        """`encoder` builds the history encoder; it is called under the seeded initialization."""
        super().__init__(n_marks, n_marks, quadrature)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.encoder = encoder()
            self.intensity_linear = nn.Linear(width, n_marks)
        self.intensity_decay = nn.Parameter(torch.full((n_marks,), -0.1))
        self.intensity_link = ScaledSoftplus(n_marks)

    def history_states(self, sequences: tuple[EventSequence, ...]) -> Tensor:
        return self.encoder(*bos_histories(sequences, self.n_marks, self.device, self.dtype))

    def _rates(self, states: Tensor, time_argument: Tensor) -> Tensor:
        logits = self.intensity_linear(states) + time_argument[..., None] * self.intensity_decay
        return self.intensity_link(logits).clamp_min(1e-10)

    def resize_outputs(self, count: int, noise: float, seed: int) -> None:
        resizer = OutputResizer(self.outputs, count, noise, seed)
        self.intensity_linear = resizer.linear(self.intensity_linear)
        self.intensity_decay = nn.Parameter(resizer.noisy(self.intensity_decay).clone())
        link = ScaledSoftplus(count)
        with torch.no_grad():
            link.log_beta.copy_(resizer.repeated(self.intensity_link.log_beta))
        self.intensity_link = link
        self.outputs = count

    def time_scalars(self) -> list[nn.Parameter]:
        return [self.intensity_decay, self.intensity_link.log_beta]


@dataclass(frozen=True)
class RoTHPConfig:
    """Set 1 of THP, the size RoTHP is reported with."""

    width: int = 64
    heads: int = 3
    layers: int = 3
    key_width: int = 16
    inner: int = 256


class RoTHPNetwork(TransformerNetwork):
    """RoTHP: rotary attention and the raw time since the last event in the intensity."""

    def __init__(
        self, n_marks: int, config: RoTHPConfig, quadrature: CompensatorQuadrature, seed: int
    ) -> None:
        super().__init__(
            n_marks,
            config.width,
            quadrature,
            seed,
            lambda: RoTHPEncoder(
                n_marks, config.width, config.layers, config.heads, config.key_width, config.inner
            ),
        )

    def intensities(self, states: Tensor, elapsed: Tensor, times: Tensor) -> Tensor:
        return self._rates(states, elapsed)


@dataclass(frozen=True)
class THPConfig:
    width: int = 64
    layers: int = 6
    heads: int = 4


class THPNetwork(TransformerNetwork):
    """THP of Zuo et al. (2020): the elapsed time is divided by the time of the last event."""

    def __init__(
        self, n_marks: int, config: THPConfig, quadrature: CompensatorQuadrature, seed: int
    ) -> None:
        super().__init__(
            n_marks,
            config.width,
            quadrature,
            seed,
            lambda: THPEncoder(n_marks, config.width, config.layers, config.heads),
        )

    def intensities(self, states: Tensor, elapsed: Tensor, times: Tensor) -> Tensor:
        previous = times - elapsed
        scale = torch.where(previous > 0, previous, torch.ones_like(previous))
        return self._rates(states, elapsed / scale)
