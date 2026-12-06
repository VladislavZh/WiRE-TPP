"""The heterogeneous synthetic data: the model of the paper with known parameters."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


def correlation_matrices(marks: int) -> list[np.ndarray]:
    """Omega_k of the four clusters, unit diagonal: no coupling; two blocks of types coupled
    negatively with each other; neighbours on the cycle of types +.35 and second neighbours
    -.35; the opposite signs.

    The off-diagonal entries nearly cancel, so the W term keeps the mean of the plain term: an
    all-positive coupling would multiply the branching and the sequences would explode.
    """
    eye = np.eye(marks)
    side = (np.arange(marks) < 3).astype(int)
    block = np.where(np.add.outer(side, side) != 1, 0.5, -0.3)
    np.fill_diagonal(block, 1.0)
    near = np.roll(eye, 1, 1) + np.roll(eye, -1, 1)
    far = np.roll(eye, 2, 1) + np.roll(eye, -2, 1)
    return [eye, block, eye + 0.35 * (near - far), eye - 0.35 * (near - far)]


@dataclass(frozen=True)
class PrototypeDesign:
    dataset_name: str = "wishart_proto_K4_C5"
    seed: int = 20261107
    components: int = 4
    marks: int = 5
    paths_per_component: int = 400
    horizon: float = 14.0
    mu: tuple = (0.7, 0.7, 0.15, 0.15, 0.45)
    beta: tuple = (20.0, 0.3, 20.0, 0.3, 2.0)
    rho: float = 0.5  # branching mass of one event over all types, before g, u and W
    own_weight: float = 0.9
    # the prototype every event type of every cluster leans on
    assignment: tuple = ((0, 1, 2, 3, 4), (1, 0, 3, 2, 4), (2, 3, 0, 1, 4), (3, 2, 1, 0, 4))
    kappa: tuple = (20.0, 40.0, 80.0, 160.0)
    alpha: tuple = (0.2, 0.4, 0.6, 0.8)
    nu: tuple = (8.0, 12.0, 20.0, 40.0)
    # g and u are little dispersed: at shapes below 24 the product g u rho reaches 1
    a: tuple = (24.0, 32.0, 48.0, 64.0)
    b: tuple = (24.0, 32.0, 40.0, 56.0)
    eps: float = 1e-6
    max_events: int = 5000
    omega: list = field(default_factory=lambda: [o.tolist() for o in correlation_matrices(5)])

    def mixing_means(self) -> np.ndarray:
        """m_kc (K, C, L): `own_weight` on the assigned prototype, the rest spread evenly."""
        rest = (1.0 - self.own_weight) / (len(self.mu) - 1)
        means = np.full((self.components, self.marks, len(self.mu)), rest)
        for cluster, row in enumerate(self.assignment):
            means[cluster, np.arange(self.marks), row] = self.own_weight
        return means


@dataclass(frozen=True)
class PathEffects:
    eta: np.ndarray  # (C, L)
    w: np.ndarray  # (C, C)
    g: float
    u: np.ndarray  # (C,)


def sample_wishart(rng: np.random.Generator, df: float, mean: np.ndarray) -> np.ndarray:
    """W ~ Wishart(df, mean / df) by the Bartlett decomposition, so that E W = mean."""
    size = len(mean)
    lower = np.linalg.cholesky(np.asarray(mean) / df)
    factor = np.tril(rng.standard_normal((size, size)), -1)
    factor[np.diag_indices(size)] = np.sqrt(rng.chisquare(df - np.arange(size)))
    return lower @ factor @ factor.T @ lower.T


def principal_root(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.sqrt(np.maximum(values, 0.0))) @ vectors.T


class PathSimulator:
    def __init__(self, design: PrototypeDesign) -> None:
        self.design = design
        self.mu, self.beta = np.asarray(design.mu), np.asarray(design.beta)

    def draw_effects(self, rng: np.random.Generator, cluster: int) -> PathEffects:
        design = self.design
        shape = design.kappa[cluster] * design.mixing_means()[cluster]
        eta = np.stack([rng.dirichlet(row) for row in shape])
        w = sample_wishart(rng, design.nu[cluster], np.asarray(design.omega[cluster]))
        g = rng.gamma(design.a[cluster], 1.0 / design.a[cluster])
        u = rng.gamma(design.b[cluster], 1.0 / design.b[cluster], design.marks)
        return PathEffects(eta, w, g, u)

    def _prototypes(self, excitation: np.ndarray, since_last: float) -> np.ndarray:
        """h (L,) from the decayed kernel sums at the last event."""
        design = self.design
        decay = np.exp(-self.beta * since_last)
        return self.mu + design.rho / design.marks * self.beta * excitation * decay

    def _intensities(self, prototypes, eta, root, alpha, scale) -> tuple[np.ndarray, np.ndarray]:
        """lambda (C,) and its bound until the next event: the prototypes only decay between
        events, and |S| in place of S bounds the W term."""
        hbar, eps = eta @ prototypes, self.design.eps
        amplitude = np.sqrt(hbar)
        rate = scale * ((1.0 - alpha) * hbar + alpha * (root @ amplitude) ** 2 + eps)
        bound = scale * ((1.0 - alpha) * hbar + alpha * (np.abs(root) @ amplitude) ** 2 + eps)
        return rate, bound

    def simulate(self, rng, cluster: int, effects: PathEffects) -> tuple[np.ndarray, np.ndarray]:
        """Event times and types on [0, horizon]."""
        design = self.design
        root, alpha = principal_root(effects.w), design.alpha[cluster]
        scale = effects.g * effects.u
        excitation = np.zeros(len(self.mu))  # sum_j exp(-beta_l (t_last - t_j))
        t = last = 0.0
        times, marks = [], []
        while True:
            _, bound = self._intensities(
                self._prototypes(excitation, t - last), effects.eta, root, alpha, scale
            )
            t += rng.exponential(1.0 / bound.sum())
            if t > design.horizon:
                return np.asarray(times), np.asarray(marks, dtype=np.int64)
            rate, _ = self._intensities(
                self._prototypes(excitation, t - last), effects.eta, root, alpha, scale
            )
            if rng.random() * bound.sum() >= rate.sum():
                continue
            if rate.sum() > bound.sum() * (1.0 + 1e-10):
                raise RuntimeError("thinning bound violated")
            marks.append(int(rng.choice(design.marks, p=rate / rate.sum())))
            times.append(t)
            excitation, last = excitation * np.exp(-self.beta * (t - last)) + 1.0, t
            if len(times) > design.max_events:
                raise RuntimeError("sequence exceeded max_events; refusing to truncate")


class PrototypeDataset:
    """`paths_per_component` non-empty sequences of every cluster, in the order of the clusters."""

    def __init__(self, design: PrototypeDesign) -> None:
        self.design = design
        self.rows: list[dict] = []
        self.effects: dict[str, list] = dict(eta=[], w=[], g=[], u=[], label=[])
        self.empty_redraws = 0
        self._generate()

    def _generate(self) -> None:
        design, simulator = self.design, PathSimulator(self.design)
        rng = np.random.default_rng(design.seed)
        for cluster in range(design.components):
            kept = 0
            while kept < design.paths_per_component:
                effects = simulator.draw_effects(rng, cluster)
                times, marks = simulator.simulate(rng, cluster, effects)
                if not len(times):  # an empty sequence carries no information: drawn again
                    self.empty_redraws += 1
                    continue
                kept += 1
                self._keep(cluster, effects, times, marks)

    def _keep(self, cluster, effects, times, marks) -> None:
        self.rows.append(
            dict(
                source_id=len(self.rows) + 1,
                label=cluster,
                horizon=self.design.horizon,
                times=times.tolist(),
                marks=marks.tolist(),
            )
        )
        values = (effects.eta, effects.w, effects.g, effects.u, cluster)
        for name, value in zip(("eta", "w", "g", "u", "label"), values):
            self.effects[name].append(value)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def true_effects(self) -> dict[str, np.ndarray]:
        return {name: np.asarray(values) for name, values in self.effects.items()}

    def manifest(self) -> dict:
        design = self.design
        counts = np.array([len(row["times"]) for row in self.rows])
        labels = np.array([row["label"] for row in self.rows])
        return dict(
            dataset=design.dataset_name,
            generator="wire_tpp.synthetic",
            design=asdict(design),
            mixing_means=design.mixing_means().tolist(),
            empty_redraws=self.empty_redraws,
            event_count=dict(
                total=int(counts.sum()),
                minimum=int(counts.min()),
                median=float(np.median(counts)),
                mean=float(counts.mean()),
                p95=float(np.percentile(counts, 95)),
                maximum=int(counts.max()),
            ),
            events_per_cluster=[
                float(counts[labels == cluster].mean()) for cluster in range(design.components)
            ],
        )


def write_dataset(output: Path, design: PrototypeDesign) -> dict:
    """events.parquet, latents.npz (the true effects of every sequence) and generation.json in
    a new directory; an existing dataset is never overwritten."""
    dataset = PrototypeDataset(design)
    output.mkdir(parents=True, exist_ok=False)
    events = output / "events.parquet"
    dataset.frame().to_parquet(events, index=False)
    np.savez_compressed(output / "latents.npz", **dataset.true_effects())
    manifest = dataset.manifest()
    manifest["events_sha256"] = hashlib.sha256(events.read_bytes()).hexdigest()
    (output / "generation.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
