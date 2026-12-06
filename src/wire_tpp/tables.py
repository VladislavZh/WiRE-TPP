"""The result tables of the paper from finished runs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wire_tpp.networks import BACKBONES
from wire_tpp.protocols import HETEROGENEOUS, REAL, SYNTHETIC


def run_name(model: str, backbone: str, dataset: str, seed: int) -> str:
    return f"{model}_{backbone}_{dataset}_s{seed}"


def baseline_run_name(method: str, dataset: str, seed: int) -> str:
    return f"baselines/{method}/{dataset}_s{seed}"


class RunIndex:
    """A run is looked up under `root` by its name; `located` names the runs kept elsewhere.
    Only finished runs (with a result.json) are found."""

    def __init__(self, root: Path, located: dict[str, str] | None = None) -> None:
        self.root, self.located = Path(root), dict(located or {})

    @classmethod
    def from_file(cls, path: Path) -> RunIndex:
        """{"root": directory, "located": {run name: directory}}"""
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(Path(record["root"]), record.get("located"))

    def _finished(self, name: str) -> Path | None:
        directory = Path(self.located[name]) if name in self.located else self.root / name
        return directory if (directory / "result.json").is_file() else None

    def model_run(self, model: str, backbone: str, dataset: str, seed: int) -> Path | None:
        return self._finished(run_name(model, backbone, dataset, seed))

    def baseline_run(self, method: str, dataset: str, seed: int) -> Path | None:
        return self._finished(baseline_run_name(method, dataset, seed))


def summary(values) -> dict:
    """Mean, sample standard deviation and count of the values that are present: a method
    without a likelihood reports none, or NaN."""
    values = [value for value in values if value is not None and np.isfinite(value)]
    if not values:
        return dict(mean=None, std=None, n=0)
    std = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return dict(mean=float(np.mean(values)), std=std, n=len(values))


def rate_with_interval(totals: np.ndarray, exposures: np.ndarray, draws: int) -> dict:
    """sum(totals) / sum(exposures) and its 95% interval over resampled sequences.

    The ratio of sums is recomputed on every resample, so long sequences weigh as they do in
    the likelihood per unit time.
    """
    pick = np.random.default_rng(0).integers(0, len(totals), size=(draws, len(totals)))
    resampled = totals[pick].sum(1) / exposures[pick].sum(1)
    return dict(
        value=float(totals.sum() / exposures.sum()),
        ci95=[float(np.quantile(resampled, 0.025)), float(np.quantile(resampled, 0.975))],
    )


BASELINES = ("dis_sc", "dmhp", "ntpp_mix", "st_tpp")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _moves(run: Path) -> tuple[int, int]:
    """Accepted and tried merge-and-split moves of a run."""
    history = _read(run / "history.json")["history"]
    kept = [row["split_move"]["kept"] for row in history if row.get("split_move")]
    return kept.count("move"), len(kept)


class SyntheticTable:
    """Rows per task: every baseline, the model on every encoder and, on the heterogeneous
    task, the model without random effects. A missing seed is reported, never filled in."""

    def __init__(self, index: RunIndex, seeds: tuple[int, ...]) -> None:
        self.index, self.seeds = index, seeds

    def _baseline_row(self, method: str, task: str) -> dict:
        tests = {
            seed: _read(run / "result.json")["test"]
            for seed in self.seeds
            if (run := self.index.baseline_run(method, task, seed)) is not None
        }
        conditional = [test.get("conditional_nll_per_exposure") for test in tests.values()]
        return dict(
            seeds=sorted(tests),
            ari=summary([test["ari"] for test in tests.values()]),
            nll=summary([test["nll_per_exposure"] for test in tests.values()]),
            # the model is scored given the first event group: the baseline that has such a
            # score is compared by it
            conditional_nll=summary(conditional),
        )

    def _model_row(self, model: str, backbone: str, task: str) -> dict:
        runs = {
            seed: run
            for seed in self.seeds
            if (run := self.index.model_run(model, backbone, task, seed)) is not None
        }
        results = [_read(run / "result.json") for run in runs.values()]
        weights = [weight for result in results for weight in result["mixture_weights"]]
        moves = [_moves(run) for run in runs.values()]
        return dict(
            seeds=sorted(runs),
            ari=summary([result["test"]["ari"] for result in results]),
            nll=summary([result["test"]["nll_per_exposure"] for result in results]),
            weights_range=[min(weights), max(weights)] if weights else None,
            moves_accepted=sum(accepted for accepted, _ in moves),
            moves_tried=sum(tried for _, tried in moves),
        )

    def build(self) -> dict:
        table = {}
        for task in SYNTHETIC:
            rows = {method: self._baseline_row(method, task) for method in BASELINES}
            models = ("full", "none") if task == HETEROGENEOUS else ("full",)
            for model in models:
                for backbone in BACKBONES:
                    rows[f"{model}_{backbone}"] = self._model_row(model, backbone, task)
            table[task] = rows
        return table


MODELS = ("plain", "full", "no_matrix")


@dataclass(frozen=True)
class TestScores:
    """Log-likelihoods of the test sequences under a selected state, given the events at the
    first event time of each: the mixing model is trained and scored this way, and the rate of
    those events is taken out of the score of a network without clusters."""

    source_ids: np.ndarray
    horizons: np.ndarray
    log_likelihood: np.ndarray

    @classmethod
    def of_run(cls, run: Path) -> TestScores:
        path = run / "selected_test_path_scores.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        scores = np.asarray(record["log_likelihood"], dtype=np.float64)
        if "first_group_log_rate" in record:
            scores = scores - np.asarray(record["first_group_log_rate"], dtype=np.float64)
        horizons = np.asarray(record["horizons"], dtype=np.float64)
        return cls(np.asarray(record["source_ids"]), horizons, scores)

    def nll(self) -> float:
        return float(-self.log_likelihood.sum() / self.horizons.sum())


class RealTable:
    """Rows per dataset and encoder. NLL: mean and sample deviation over seeds. A difference
    `a - b` of NLL (positive: b is better) is taken on the per-sequence scores averaged over
    the seeds that have both models, with an interval over resampled sequences."""

    def __init__(self, index: RunIndex, seeds: tuple[int, ...], draws: int = 10000) -> None:
        self.index, self.seeds, self.draws = index, seeds, draws

    def _scores(self, dataset: str, backbone: str) -> dict[tuple[str, int], TestScores]:
        scores = {}
        for model in MODELS:
            for seed in self.seeds:
                run = self.index.model_run(model, backbone, dataset, seed)
                if run is not None:
                    scores[model, seed] = TestScores.of_run(run)
        first = next(iter(scores.values()), None)
        for (model, seed), item in scores.items():
            if not np.array_equal(item.source_ids, first.source_ids):
                raise ValueError(f"{dataset} {backbone} {model} seed {seed}: other test sequences")
        return scores

    def _difference(self, scores: dict, worse: str, better: str, among: tuple[str, ...]) -> dict:
        """NLL(worse) - NLL(better) over the seeds that have every model of `among`."""
        seeds = [seed for seed in self.seeds if all((model, seed) in scores for model in among)]
        if not seeds:
            return dict(seeds=[])
        gain = np.mean(
            [scores[better, s].log_likelihood - scores[worse, s].log_likelihood for s in seeds],
            axis=0,
        )
        horizons = scores[better, seeds[0]].horizons
        return dict(seeds=seeds, **rate_with_interval(gain, horizons, self.draws))

    def _row(self, dataset: str, backbone: str) -> dict:
        scores = self._scores(dataset, backbone)
        row = {
            model: summary([item.nll() for (name, _), item in scores.items() if name == model])
            for model in MODELS
        }
        row["gain"] = self._difference(scores, "plain", "full", ("plain", "full"))
        row["matrix_gain"] = self._difference(scores, "no_matrix", "full", MODELS)
        row["clusters_gain"] = self._difference(scores, "plain", "no_matrix", MODELS)
        return row

    def build(self) -> dict:
        return {
            f"{dataset}_{backbone}": self._row(dataset, backbone)
            for dataset in REAL
            for backbone in BACKBONES
        }


SEEDS = (0, 1, 2)


def _cell(stat: dict) -> str:
    if stat["mean"] is None:
        return "--"
    spread = f" ± {stat['std']:.3f}" if stat["std"] is not None else ""
    return f"{stat['mean']:.3f}{spread} (n={stat['n']})"


def _difference(difference: dict) -> str:
    if not difference["seeds"]:
        return "--"
    low, high = difference["ci95"]
    return f"{difference['value']:+.3f} [{low:+.3f}, {high:+.3f}]"


class PaperTables:
    def __init__(self, index: RunIndex, seeds: tuple[int, ...] = SEEDS, draws: int = 10000) -> None:
        self.synthetic = SyntheticTable(index, seeds)
        self.real = RealTable(index, seeds, draws)

    def build(self) -> dict:
        return dict(synthetic=self.synthetic.build(), real=self.real.build())

    @staticmethod
    def _synthetic_lines(table: dict) -> list[str]:
        lines = ["synthetic: test ARI | test NLL per unit time"]
        for task, rows in table.items():
            for name, row in rows.items():
                extra = ""
                if "weights_range" in row:
                    moves = f"{row['moves_accepted']}/{row['moves_tried']}"
                    extra = f"  weights {row['weights_range']}  moves {moves}"
                elif row["conditional_nll"]["mean"] is not None:
                    extra = f"  conditional NLL {_cell(row['conditional_nll'])}"
                scores = f"ARI {_cell(row['ari']):26s} NLL {_cell(row['nll'])}"
                lines.append(f"  {task:20s} {name:12s} {scores}{extra}")
        return lines

    @staticmethod
    def _real_lines(table: dict) -> list[str]:
        lines = ["real: test NLL per unit time given the first event group; a - b > 0: b is better"]
        for name, row in table.items():
            nll = "  ".join(f"{model} {_cell(row[model])}" for model in MODELS)
            lines.append(f"  {name:14s} {nll}")
            lines.append(
                f"  {'':14s} plain - full {_difference(row['gain'])}"
                f"  no_matrix - full {_difference(row['matrix_gain'])}"
                f"  plain - no_matrix {_difference(row['clusters_gain'])}"
            )
        return lines

    @classmethod
    def report(cls, tables: dict) -> str:
        return "\n".join(
            cls._synthetic_lines(tables["synthetic"]) + cls._real_lines(tables["real"])
        )
