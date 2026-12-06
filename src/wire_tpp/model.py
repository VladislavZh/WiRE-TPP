"""WiRE-TPP: a mixture of point processes over one intensity network in which every sequence
draws its own random effects; and the same network without clusters."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.utils.checkpoint
from torch import Tensor, nn

from wire_tpp.likelihood import (
    INTENSITY_FLOOR,
    PathTerms,
    first_group,
    integrate_scales,
    point_process_log_likelihood,
)
from wire_tpp.networks.base import IntensityNetwork, TPPTrace
from wire_tpp.seeds import stream_seed
from wire_tpp.wishart import (
    OMEGA_FLOOR,
    omega_from_raw,
    principal_root,
    raw_from_omega,
    sample_wishart,
)

VARIANTS = ("full", "no_matrix", "none")
# cluster laws a variant does not use and so does not train
UNUSED = {
    "full": (),
    "no_matrix": ("raw_omega", "log_nu_excess", "alpha"),
    "none": ("raw_omega", "log_nu_excess", "alpha", "log_kappa", "log_a", "log_b"),
}
TRAIN_DRAWS, EVAL_DRAWS = 256, 1024
DRAW_CHUNK = 256
# bounds on the elements of the largest (N, K, draws, C, rows) tensor of a chunk of draws: after
# an out-of-memory error, and in the final evaluation, which scores long batches at once
FALLBACK_BUDGET, FINAL_BUDGET = 5e7, 2e8
# shapes a_k, b_k above 5e4 switch an effect off (relative spread below 0.5%); the same bound on
# nu_k - (C - 1) keeps the gradient of the gamma sampler finite
LOG_SHAPE_BOUNDS = (math.log(0.001), math.log(5e4))
LOG_NU_EXCESS_MAX = math.log(5e4)
INITIAL_NU, INITIAL_SHAPE = 32.0, 16.0  # centres of the initial nu_k and of a_k, b_k
INITIAL_LOG_SHAPE_BOUNDS = (math.log(0.05), math.log(5e4))
KAPPA_PER_PROTOTYPE = 2.0  # the initial kappa_kc is drawn around this times L
TINY_SHAPE = 1e-6


@dataclass(frozen=True)
class OptimizerConfig:
    """Adam rates. `time_scalar_lr` puts the scalars that set the time shape of a transformer
    output in a group of their own: at the network rate they travel at the speed limit of Adam
    for a whole fit and do not reach a fast decay."""

    network_lr: float = 1e-3
    weight_decay: float = 1e-5
    omega_lr: float = 1e-2
    cluster_lr: float = 1e-2
    cluster_betas: tuple[float, float] = (0.9, 0.95)
    time_scalar_lr: float | None = None


def _adam(
    model: nn.Module, config: OptimizerConfig, cluster_groups: list[list]
) -> torch.optim.Adam:
    """The network group (everything not named otherwise), the time scalars if they have their
    own rate, then the cluster groups: the mixing matrices and the other cluster laws."""
    timed = model.network.time_scalars() if config.time_scalar_lr is not None else []
    named = timed + [p for group in cluster_groups for p in group]
    network = [p for p in model.parameters() if all(p is not q for q in named)]
    groups = [dict(params=network, lr=config.network_lr, weight_decay=config.weight_decay)]
    if timed:
        groups.append(dict(params=timed, lr=config.time_scalar_lr, weight_decay=0.0))
    for parameters, lr in zip(cluster_groups, (config.omega_lr, config.cluster_lr), strict=False):
        groups.append(dict(params=parameters, lr=lr, betas=config.cluster_betas, weight_decay=0.0))
    return torch.optim.Adam(groups)


def random_start(clusters: int, marks: int, prototypes: int, generator) -> dict[str, Tensor]:
    """Initial laws of the clusters, drawn so that no two clusters start identical:

    Omega_k   a Wishart(C + 1, I) draw normalized to trace C,
    alpha_k   uniform on (0, 1),
    nu_k - (C - 1), a_k, b_k   log-normal around their centres with unit log-variance,
    m_kc      softmax of standard normal logits,
    kappa_kc  log-normal around 2 L.
    """

    def normal(*shape: int) -> Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.float64)

    factor = normal(clusters, marks, marks + 1)
    wishart = factor @ factor.transpose(1, 2)
    omega = marks * wishart / wishart.diagonal(dim1=1, dim2=2).sum(-1)[:, None, None]
    omega = (1 - OMEGA_FLOOR) * omega + OMEGA_FLOOR * torch.eye(marks, dtype=torch.float64)
    log_nu_excess = math.log(INITIAL_NU - (marks - 1)) + normal(clusters)
    start = dict(
        raw_omega=raw_from_omega(omega),
        alpha=torch.rand(clusters, generator=generator, dtype=torch.float64),
        log_nu_excess=log_nu_excess.clamp(max=LOG_NU_EXCESS_MAX),
        log_a=(math.log(INITIAL_SHAPE) + normal(clusters)).clamp(*INITIAL_LOG_SHAPE_BOUNDS),
        log_b=(math.log(INITIAL_SHAPE) + normal(clusters)).clamp(*INITIAL_LOG_SHAPE_BOUNDS),
        logit_mix=normal(clusters, marks, prototypes),
        log_kappa=math.log(KAPPA_PER_PROTOTYPE * prototypes) + normal(clusters, marks),
    )
    return {name: value.float() for name, value in start.items()}


def _checkpointed(function, enabled: bool, *inputs: Tensor):
    """Call under activation checkpointing: the large per-draw intermediates are recomputed in
    the backward pass instead of being stored (same gradient, less memory)."""
    if enabled and torch.is_grad_enabled():
        return torch.utils.checkpoint.checkpoint(function, *inputs, use_reentrant=False)
    return function(*inputs)


class WireTPP(nn.Module):
    """K clusters over C event types and the L outputs (prototypes) of one intensity network.

    A sequence of cluster k draws once its mixing weights eta_c ~ Dirichlet(kappa_kc m_kc) for
    every type, its mixing matrix W ~ Wishart(nu_k, Omega_k / nu_k), which enters with weight
    alpha_k, and its scales g ~ Gamma(a_k, a_k), u_c ~ Gamma(b_k, b_k). `forward` gives
    log p_k(X) of every sequence and cluster: a Monte Carlo average over draws of (eta, W) with
    the scales integrated exactly.

    Variants: 'full'; 'no_matrix' leaves W out (alpha_k = 0); 'none' has no random effects at
    all (eta_kc = m_kc, g = u_c = 1) and is a plain mixture of K processes.

    `draw_budget` bounds the memory of a call: the draws are taken in chunks small enough for
    it, and every chunk is recomputed in the backward pass. It regroups the draws only.
    """

    def __init__(
        self,
        network: IntensityNetwork,
        n_clusters: int,
        seed: int,
        variant: str = "full",
        draw_budget: float | None = None,
    ) -> None:
        super().__init__()
        self.network, self.seed, self.draw_budget = network, seed, draw_budget
        self.n_clusters, self.n_marks = n_clusters, network.n_marks
        self.mixing_matrix, self.random_effects = variant == "full", variant != "none"
        self.train_draws, self.eval_draws = (
            (TRAIN_DRAWS, EVAL_DRAWS) if self.random_effects else (1, 1)
        )
        self.training_calls = 0  # every training call takes fresh draws

        generator = torch.Generator().manual_seed(stream_seed(seed, "cluster start"))
        start = random_start(n_clusters, network.n_marks, network.outputs, generator)
        if not self.mixing_matrix:
            start["alpha"].zero_()
        self.mixture_logits = nn.Parameter(torch.zeros(n_clusters))
        for name, value in start.items():
            setattr(self, name, nn.Parameter(value, requires_grad=name not in UNUSED[variant]))

    # ------------------------------------------------------------------ the laws of the clusters

    def log_weights(self) -> Tensor:
        return torch.log_softmax(self.mixture_logits, dim=0)

    def omega(self) -> Tensor:
        return omega_from_raw(self.raw_omega)

    def nu(self) -> Tensor:
        return (self.n_marks - 1) + self.log_nu_excess.exp()

    def cluster_parameters(self) -> list[nn.Parameter]:
        """Everything a cluster owns except its weight."""
        names = ("raw_omega", "alpha", "log_nu_excess", "log_a", "log_b", "logit_mix", "log_kappa")
        return [getattr(self, name) for name in names]

    def configure_optimizer(self, config: OptimizerConfig) -> torch.optim.Adam:
        laws = [p for p in self.cluster_parameters() if p is not self.raw_omega]
        return _adam(self, config, [[self.raw_omega], laws])

    @torch.no_grad()
    def project(self) -> None:
        """Return the parameters to their domains after an optimizer step."""
        for parameter in self.cluster_parameters():
            if not torch.isfinite(parameter).all():
                raise RuntimeError("nonfinite cluster parameters")
        self.alpha.clamp_(0.0, 1.0)
        self.log_nu_excess.clamp_(max=LOG_NU_EXCESS_MAX)
        self.log_a.clamp_(*LOG_SHAPE_BOUNDS)
        self.log_b.clamp_(*LOG_SHAPE_BOUNDS)

    @torch.no_grad()
    def merge_and_split(self, absorbed: int, into: int, split: int) -> None:
        """Cluster `absorbed` gives its weight to `into` and becomes a copy of `split`, which
        shares its own weight with the copy equally."""
        for parameter in self.cluster_parameters():
            parameter[absorbed] = parameter[split]
        pi = torch.softmax(self.mixture_logits.double(), -1)
        pi[into] = pi[into] + pi[absorbed]
        pi[split] = pi[absorbed] = pi[split] / 2
        self.mixture_logits.copy_((pi.log() - pi.log().mean()).to(self.mixture_logits.dtype))

    @torch.no_grad()
    def summary(self) -> dict[str, list]:
        """The learned laws as plain numbers, for the training history."""
        marks = self.n_marks
        off_diagonal = self.omega().cpu() * (1 - torch.eye(marks))
        return dict(
            weights=self.log_weights().exp().tolist(),
            alpha_k=self.alpha.tolist(),
            nu_k=self.nu().tolist(),
            a_k=self.log_a.exp().tolist(),
            b_k=self.log_b.exp().tolist(),
            omega_offdiag_k=off_diagonal.abs().sum((-1, -2)).div(marks * (marks - 1)).tolist(),
            mix_kc=torch.softmax(self.logit_mix, -1).tolist(),
            kappa_kc=self.log_kappa.exp().tolist(),
        )

    # ------------------------------------------------------------------ sampling of the effects

    def _generator(self, trace: TPPTrace) -> torch.Generator:
        """Training calls take fresh draws; evaluation calls take draws fixed by the data of
        the batch, so the same sequences meet the same random numbers at every evaluation."""
        if self.training:
            key = ("training", self.training_calls)
            self.training_calls += 1
        else:
            moment = float(trace.event_times.double().sum()) if trace.event_times.numel() else 0.0
            key = ("evaluation", int(moment * 1000.0), trace.n_paths)
        generator = torch.Generator(device=trace.event_rates.device)
        return generator.manual_seed(stream_seed(self.seed, *key))

    def _sample_matrix_roots(self, paths: int, samples: int, generator) -> Tensor:
        """S = W^(1/2) (N, K, S, C, C) of W ~ Wishart(nu_k, Omega_k / nu_k), by pathwise draws:
        the gradient reaches Omega_k and nu_k."""
        omega = self.omega()[None].expand(paths, -1, -1, -1)
        nu = self.nu()[None].expand(paths, -1)
        return principal_root(sample_wishart(omega, nu, samples, generator))

    def _sample_mixing_weights(self, logits: Tensor, paths: int, samples: int, generator) -> Tensor:
        """eta (N, K, S, C, L) ~ Dirichlet(kappa_kc m_kc) with m = softmax(logits), by pathwise
        gamma draws; without random effects eta is m itself. `logits` are (K, C, L), or
        (N, K, C, L) when shifted sequence by sequence."""
        means = torch.softmax(logits, -1)
        if means.dim() == 3:
            means = means[None]
        shape = (paths, -1, samples, -1, -1)
        if not self.random_effects:
            return means[:, :, None].expand(shape)
        concentration = (self.log_kappa.exp()[..., None] * means)[:, :, None].expand(shape)
        gamma = torch._standard_gamma(concentration.clamp_min(TINY_SHAPE), generator=generator)
        return gamma / gamma.sum(-1, keepdim=True).clamp_min(torch.finfo(gamma.dtype).tiny)

    # ------------------------------------------------------------------ the likelihood

    def _draw_count(self) -> int:
        return self.train_draws if self.training else self.eval_draws

    def _chunk_size(self, trace: TPPTrace, requested: int | None) -> int:
        chunk = requested or min(DRAW_CHUNK, self.train_draws)
        if self.draw_budget:
            rows = 1
            if trace.integral_paths.numel():
                rows = int(torch.bincount(trace.integral_paths, minlength=trace.n_paths).max())
            largest = trace.n_paths * self.n_clusters * self.n_marks * rows
            chunk = max(1, min(chunk, int(self.draw_budget) // max(1, largest)))
        return chunk

    def _draw_terms(self, terms: PathTerms, logits, samples: int, generator, checkpoint: bool):
        """Event log-intensity sums (N, K, S) and compensators (N, K, S, C) at fresh draws."""
        paths = terms.counts.shape[0]
        if not self.mixing_matrix:
            eta = self._sample_mixing_weights(logits, paths, samples, generator)
            return _checkpointed(terms.plain, checkpoint, eta)
        roots = self._sample_matrix_roots(paths, samples, generator)
        eta = self._sample_mixing_weights(logits, paths, samples, generator)
        return _checkpointed(lambda s, e: terms.mixed(e, s, self.alpha), checkpoint, roots, eta)

    def draw_scores(
        self, trace: TPPTrace, type_offset=None, mixing_offset=None, chunk: int | None = None
    ) -> Iterator[Tensor]:
        """log p_k(X | draws) (N, K, s), one chunk of draws at a time.

        `type_offset` (N, K, C) and `mixing_offset` (N, K, C, L) shift the log intensity of
        every type and the mixing logits sequence by sequence (zero in the model itself; the
        merge-and-split move differentiates the scores in them).
        """
        if trace.event_rates.is_cuda:
            torch.cuda.empty_cache()  # batches of varying length otherwise fragment the pool
        total, chunk = self._draw_count(), self._chunk_size(trace, chunk)
        checkpoint = self.draw_budget is not None and chunk < total
        generator = self._generator(trace)
        logits = self.logit_mix if mixing_offset is None else self.logit_mix + mixing_offset
        terms = PathTerms(trace, self.n_marks)
        for start in range(0, total, chunk):
            samples = min(chunk, total - start)
            events, compensators = self._draw_terms(terms, logits, samples, generator, checkpoint)
            if type_offset is not None:
                events = events + torch.einsum("nc,nkc->nk", terms.counts, type_offset)[:, :, None]
                compensators = compensators * type_offset.exp()[:, :, None, :]
            if self.random_effects:
                yield integrate_scales(events, compensators, terms.counts, self.log_a, self.log_b)
            else:
                yield events - compensators.sum(-1)

    def _average(self, trace: TPPTrace, type_offset, mixing_offset) -> Tensor:
        pieces = list(self.draw_scores(trace, type_offset, mixing_offset))
        return torch.logsumexp(torch.cat(pieces, 2), 2) - math.log(self._draw_count())

    def cluster_scores(self, trace: TPPTrace, type_offset=None, mixing_offset=None) -> Tensor:
        """log p_k(X) (N, K): the log of the mean over the draws. After an out-of-memory error
        the call is repeated once in small chunks of draws."""
        try:
            return self._average(trace, type_offset, mixing_offset)
        except (torch.OutOfMemoryError, RuntimeError) as error:
            if not (isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error)):
                raise
        torch.cuda.empty_cache()
        with self._budget(FALLBACK_BUDGET):
            print(
                f"out of memory: call repeated with draw budget {self.draw_budget:.0e}",
                file=sys.stderr,
            )
            return self._average(trace, type_offset, mixing_offset)

    def forward(self, sequences) -> Tensor:
        """log p_k(X) (N, K) of every sequence under every cluster."""
        return self.cluster_scores(self.network(sequences))

    # ------------------------------------------------------------------ modes and state

    @contextmanager
    def _budget(self, limit: float):
        saved, self.draw_budget = self.draw_budget, min(self.draw_budget or limit, limit)
        try:
            yield
        finally:
            self.draw_budget = saved

    @contextmanager
    def evaluation_draws(self, count: int):
        """Score evaluation calls with `count` draws inside the block."""
        saved, self.eval_draws = self.eval_draws, count if self.random_effects else 1
        try:
            yield
        finally:
            self.eval_draws = saved

    @contextmanager
    def final_evaluation(self):
        """The precise quadrature of the network, and bounded chunks of draws."""
        with self.network.quadrature.final_evaluation(), self._budget(FINAL_BUDGET):
            yield

    def selected_extras(self, sequences) -> dict:
        """Nothing beyond the scores is recorded for the selected state."""
        return {}

    def stream_state(self) -> dict:
        """Position of the random streams of training, for an exact continuation."""
        return dict(training_calls=self.training_calls)

    def load_stream_state(self, state: dict) -> None:
        self.training_calls = state["training_calls"]


class PlainTPP(nn.Module):
    """The same network without clusters: its outputs are the intensities of the event types.
    It has the interface of the mixture with a single cluster."""

    def __init__(self, network: IntensityNetwork) -> None:
        super().__init__()
        self.network = network

    def forward(self, sequences) -> Tensor:
        """(N, 1) log-likelihood of every sequence."""
        return point_process_log_likelihood(self.network(sequences))[:, None]

    def log_weights(self) -> Tensor:
        return torch.zeros(1, device=self.network.device, dtype=self.network.dtype)

    def configure_optimizer(self, config: OptimizerConfig) -> torch.optim.Adam:
        return _adam(self, config, [])

    def project(self) -> None:
        pass

    def summary(self) -> dict:
        return {}

    @contextmanager
    def final_evaluation(self):
        with self.network.quadrature.final_evaluation():
            yield

    @torch.no_grad()
    def selected_extras(self, sequences, batch: int = 8) -> dict:
        """The log-intensity sum of the events at the first event time of every sequence: what
        a likelihood conditional on that group leaves out. With it the scores can be compared
        with the mixture, which is conditional."""
        pieces = []
        for start in range(0, len(sequences), batch):
            trace = self.network(sequences[start : start + batch])
            first = first_group(trace)
            rates = trace.event_rates[first].gather(1, trace.event_marks[first, None])[:, 0]
            rates = (rates + INTENSITY_FLOOR).double().clamp_min(1e-12).log()
            total = torch.zeros(trace.n_paths, dtype=torch.float64, device=rates.device)
            pieces.append(total.index_add(0, trace.event_paths[first], rates).cpu())
        return dict(first_group_log_rate=torch.cat(pieces).tolist())

    def stream_state(self) -> dict:
        return dict(quadrature=self.network.quadrature.training.draw)

    def load_stream_state(self, state: dict) -> None:
        self.network.quadrature.training.draw = state["quadrature"]
