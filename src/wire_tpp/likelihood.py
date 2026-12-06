"""The likelihood of a sequence given its random effects.

With mixing weights eta, mixing matrix W and scales g, u_c drawn for the sequence, the intensity
of event type c is lambda_c(t) = g u_c mu_c(t),

    hbar_c(t) = sum_l eta_cl h_l(t),
    mu_c(t)   = (1 - alpha) hbar_c(t) + alpha ((S sqrt(hbar(t)))_c)^2 + floor,   S = W^(1/2),

where h_l are the outputs of the network (the prototypes). `PathTerms` gives the two terms of
the likelihood of mu, the sum of log mu at the events and the compensators int mu_c dt, and
`integrate_scales` integrates g and u_c out of the result exactly.

The effects are held along the whole sequence, so hbar at all its rows is one product and the
compensator of the W term goes through the moment matrix of the sequence,
int ((S sqrt(hbar))_c)^2 dt = (S G S)_cc with G = int sqrt(hbar) sqrt(hbar)^T dt.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from wire_tpp.networks.base import TPPTrace
from wire_tpp.wishart import small_matmul

INTENSITY_FLOOR = 1e-6
HERMITE_NODES = 48  # error below 1e-8 nats down to a = 0.05
NEWTON_STEPS = 30


def first_group(trace: TPPTrace) -> Tensor:
    """(E,) True at the events at the first event time of their sequence."""
    start = torch.ones_like(trace.event_paths, dtype=torch.bool)
    start[1:] = trace.event_paths[1:] != trace.event_paths[:-1]
    first_time = trace.event_times.new_zeros(trace.n_paths).index_copy(
        0, trace.event_paths[start], trace.event_times[start]
    )
    return trace.event_times == first_time[trace.event_paths]


def point_process_log_likelihood(trace: TPPTrace) -> Tensor:
    """(N,) log-likelihood of every sequence when the network outputs are the intensities of
    the event types themselves (no clusters, no random effects)."""
    scores = trace.event_rates.new_zeros(trace.n_paths)
    if trace.event_times.numel():
        own = (trace.event_rates + INTENSITY_FLOOR).gather(1, trace.event_marks[:, None])[:, 0]
        scores.index_add_(0, trace.event_paths, own.clamp_min(1e-12).log())
    integral = trace.integral_weights * (trace.integral_rates + INTENSITY_FLOOR).sum(1)
    return scores.index_add_(0, trace.integral_paths, -integral)


def _slots(paths: Tensor, n: int) -> Tensor:
    """(N, R) row index of every slot of every sequence, -1 for padding; R the most rows."""
    counts = torch.bincount(paths, minlength=n)
    order = torch.argsort(paths, stable=True)
    starts = (torch.cumsum(counts, 0) - counts)[paths[order]]
    position = torch.arange(len(paths), device=paths.device) - starts
    width = max(int(counts.max()) if len(paths) else 0, 1)
    slots = torch.full((n, width), -1, dtype=torch.long, device=paths.device)
    slots[paths[order], position] = order
    return slots


def _mix(eta: Tensor, prototypes: Tensor) -> Tensor:
    """hbar (N, K, S, C, R) from eta (N, K, S, C, L) and the prototype rows (N, R, L)."""
    n, k, samples, c, count = eta.shape
    mixed = torch.matmul(eta.reshape(n, k * samples * c, count), prototypes.transpose(1, 2))
    return mixed.reshape(n, k, samples, c, -1)


class PathTerms:
    """The rows of a trace as padded tables per sequence, and the two likelihood terms of mu.

    The events at the first event time of every sequence are left out of the event term and of
    the counts: a sequence starts at its first event, so their rate has no compensator before
    it and would grow without bound in training. The likelihood is conditional on that group.
    """

    def __init__(self, trace: TPPTrace, n_marks: int) -> None:
        n = trace.n_paths
        slots = _slots(trace.event_paths, n)
        rows, counted = slots.clamp_min(0), ~first_group(trace)
        self.event_valid = (slots >= 0) & counted[rows]
        self.event_prototypes = torch.where(
            self.event_valid[..., None], trace.event_rates[rows].clamp_min(0.0), 1.0
        )
        self.event_marks = trace.event_marks[rows].masked_fill(~self.event_valid, 0)
        slots = _slots(trace.integral_paths, n)
        rows, valid = slots.clamp_min(0), slots >= 0
        self.integral_prototypes = torch.where(
            valid[..., None], trace.integral_rates[rows].clamp_min(0.0), 1.0
        )
        self.weights = torch.where(valid, trace.integral_weights[rows], 0.0)
        self.counts = self._type_counts(trace, counted, n_marks)

    @staticmethod
    def _type_counts(trace: TPPTrace, counted: Tensor, n_marks: int) -> Tensor:
        """(N, C) number of counted events of every type."""
        counts = trace.event_rates.new_zeros(trace.n_paths, n_marks)
        if counted.any():
            onehot = torch.nn.functional.one_hot(trace.event_marks[counted], n_marks).to(counts)
            counts = counts.index_add(0, trace.event_paths[counted], onehot)
        return counts

    def _own_type(self, values: Tensor) -> Tensor:
        """(N, K, S, E) entry of the type of every event from values (N, K, S, C, E)."""
        index = self.event_marks[:, None, None, None, :].expand(-1, *values.shape[1:3], 1, -1)
        return values.gather(3, index)[:, :, :, 0]

    def _log_rates(self, rates: Tensor) -> Tensor:
        return (rates.clamp_min(1e-12).log() * self.event_valid[:, None, None, :]).sum(-1)

    def _exposure_floor(self) -> Tensor:
        return INTENSITY_FLOOR * self.weights.sum(1)[:, None, None, None]

    def _direct_compensators(self, eta: Tensor) -> Tensor:
        integrated = torch.einsum("nr,nrl->nl", self.weights, self.integral_prototypes)
        return torch.einsum("nkscl,nl->nksc", eta, integrated)

    def plain(self, eta: Tensor) -> tuple[Tensor, Tensor]:
        """Without the mixing matrix (alpha = 0): event log-intensity sums (N, K, S) and
        per-type compensators (N, K, S, C)."""
        own = self._own_type(_mix(eta, self.event_prototypes))
        events = self._log_rates(own + INTENSITY_FLOOR)
        return events, self._direct_compensators(eta) + self._exposure_floor()

    def mixed(self, eta: Tensor, roots: Tensor, alpha: Tensor) -> tuple[Tensor, Tensor]:
        """With the mixing matrix: roots (N, K, S, C, C) are S, alpha (K,) its weight."""
        alpha = alpha[None, :, None, None]
        hbar = _mix(eta, self.event_prototypes)
        through_matrix = torch.matmul(roots, hbar.sqrt()).square()
        own, cross = self._own_type(hbar), self._own_type(through_matrix)
        events = self._log_rates((1.0 - alpha) * own + alpha * cross + INTENSITY_FLOOR)

        amplitude = _mix(eta, self.integral_prototypes).sqrt()
        weighted = amplitude * self.weights[:, None, None, None, :]
        moment = torch.matmul(weighted, amplitude.transpose(-1, -2))
        through_matrix = (small_matmul(roots, moment) * roots).sum(-1)
        direct = self._direct_compensators(eta)
        compensators = (1.0 - alpha) * direct + alpha * through_matrix + self._exposure_floor()
        return events, compensators


# Exact integral over the scales. Each u_c ~ Gamma(b, b) is gamma-Poisson conjugate, which leaves
# a one-dimensional integral over x = log g with g ~ Gamma(a, a),
#
#     phi(x) = (a + n) x - a e^x - sum_c (b + n_c) log(b + e^x M_c),
#
# n_c the event counts and M_c the compensators of mu_c. phi is strictly concave, so the integral
# is taken by Gauss-Hermite quadrature centred at its mode with the Laplace width; the nodes are
# held fixed for the gradient (the change of variables is exact for any centre and width).


def _phi(x, a, total, b, counts, compensators):
    ex = x.exp()
    interaction = (b + counts)[..., None, :] * torch.log(
        b[..., None, :] + ex[..., None] * compensators[..., None, :]
    )
    return (a + total) * x - a * ex - interaction.sum(-1)


@torch.no_grad()
def _laplace_centre(a, total, b, counts, compensators):
    """Mode of phi by Newton steps and the width of its Laplace approximation."""
    x = torch.log((a + total) / (a + compensators.sum(-1)))
    for _ in range(NEWTON_STEPS):
        ex = x.exp()
        frac = ex[..., None] * compensators / (b[..., None] + ex[..., None] * compensators)
        d1 = (a + total) - a * ex - ((b[..., None] + counts) * frac).sum(-1)
        d2 = -a * ex - ((b[..., None] + counts) * frac * (1 - frac)).sum(-1)
        x = x - (d1 / d2).clamp(-5.0, 5.0)
    ex = x.exp()
    frac = ex[..., None] * compensators / (b[..., None] + ex[..., None] * compensators)
    d2 = -a * ex - ((b[..., None] + counts) * frac * (1 - frac)).sum(-1)
    return x, (-1.0 / d2).sqrt()


def integrate_scales(
    events: Tensor, compensators: Tensor, counts: Tensor, log_a: Tensor, log_b: Tensor
) -> Tensor:
    """log p(X | eta, W) (N, K, S) with g and u_c integrated out, from the event log-intensity
    sums (N, K, S), the per-type compensators (N, K, S, C) and the per-type counts (N, C);
    in float64 inside."""
    m = compensators.double()
    shape = m.shape[:-1]
    a = log_a.double().to(m.device).exp()[None, :, None].expand(shape)
    b = log_b.double().to(m.device).exp()[None, :, None].expand(shape)
    nc = counts.double().to(m.device)[:, None, None, :].expand(m.shape)
    total = nc.sum(-1)
    centre, width = _laplace_centre(a, total, b, nc, m)
    z, w = np.polynomial.hermite.hermgauss(HERMITE_NODES)
    z = torch.as_tensor(z, device=m.device, dtype=m.dtype)
    log_w = torch.as_tensor(np.log(w), device=m.device, dtype=m.dtype)
    x = centre[..., None] + math.sqrt(2.0) * width[..., None] * z
    phi = _phi(x, a[..., None], total[..., None], b[..., None], nc, m)
    log_integral = torch.log(math.sqrt(2.0) * width) + torch.logsumexp(log_w + phi + z * z, -1)
    gamma_g = a * a.log() - torch.lgamma(a)
    b_c = b[..., None]
    gamma_u = (torch.lgamma(b_c + nc) - torch.lgamma(b_c) + b_c * b_c.log()).sum(-1)
    return events + (log_integral + gamma_g + gamma_u).to(events.dtype)
