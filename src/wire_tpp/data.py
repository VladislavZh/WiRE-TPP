"""Event sequences: reading the packed files, the split, the time normalization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EventSequence:
    """One observed marked-event sequence on [0, horizon]."""

    times: np.ndarray
    marks: np.ndarray
    horizon: float

    def __post_init__(self) -> None:
        if self.times.ndim != 1 or self.times.shape != self.marks.shape or self.times.size == 0:
            raise ValueError("times and marks must be aligned non-empty vectors")
        if not np.all(np.isfinite(self.times)) or not np.isfinite(self.horizon):
            raise ValueError("times and horizon must be finite")
        if np.any(np.diff(self.times) < 0.0):
            raise ValueError("event times must be sorted")
        if np.any(self.times < 0.0) or np.any(self.times > self.horizon):
            raise ValueError("events must lie inside the observation horizon")

    @property
    def count(self) -> int:
        return int(self.times.size)


@dataclass(frozen=True)
class DatasetPartition:
    """Aligned sequences, class labels (-1 when unknown) and source identifiers."""

    sequences: tuple[EventSequence, ...]
    labels: np.ndarray
    source_ids: np.ndarray

    @property
    def event_count(self) -> int:
        return sum(sequence.count for sequence in self.sequences)

    @property
    def exposure(self) -> float:
        """Total observation time of the partition."""
        return float(sum(sequence.horizon for sequence in self.sequences))

    def select(self, indices: np.ndarray) -> DatasetPartition:
        return DatasetPartition(
            tuple(self.sequences[int(index)] for index in indices),
            self.labels[indices],
            self.source_ids[indices],
        )


@dataclass(frozen=True)
class DatasetSplit:
    train: DatasetPartition
    validation: DatasetPartition
    test: DatasetPartition


@dataclass(frozen=True)
class DatasetSource:
    """Raw sequences of one dataset before splitting and time normalization."""

    name: str
    n_classes: int
    n_marks: int
    sequences: tuple[EventSequence, ...]
    labels: np.ndarray
    source_ids: np.ndarray
    fixed_split: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


@dataclass(frozen=True)
class PreparedDataset:
    """A normalized dataset: its dimensions and its three partitions."""

    name: str
    n_classes: int
    n_marks: int
    split: DatasetSplit


UNIX_SECONDS = 100000000.0
SECONDS_PER_DAY = 86400.0


@dataclass(frozen=True)
class TimeNormalization:
    """Multiplicative time scale: a unit conversion times the rate of an exponential fit."""

    unit_rate: float
    exponential_rate: float

    @property
    def rate(self) -> float:
        return self.unit_rate * self.exponential_rate


class P99TimeNormalizer:
    """Scale time by the rate of an exponential law fitted to the inter-event gaps below their
    99th percentile (the normalization of COTIC), and start every sequence at its first event."""

    @staticmethod
    def _truncated_mean_ratio(value: float) -> float:
        """Mean of an exponential law truncated at its P99, relative to the truncation point."""
        if value < 0.0001:
            return 0.5 - value / 12.0 + value**3 / 720.0
        if value > 50.0:
            return 1.0 / value
        return 1.0 / value - 1.0 / np.expm1(value)

    @classmethod
    def fit(cls, train: tuple[EventSequence, ...]) -> TimeNormalization:
        largest = max(float(np.abs(sequence.times).max()) for sequence in train)
        unit_rate = 1.0 / SECONDS_PER_DAY if largest >= UNIX_SECONDS else 1.0
        gaps = np.concatenate(
            [np.diff(sequence.times) * unit_rate for sequence in train if sequence.count > 1]
        )
        percentile = float(np.quantile(gaps, 0.99))
        if not np.isfinite(percentile) or percentile <= 0.0:
            raise ValueError("the 99th percentile of the gaps must be finite and positive")
        truncated_mean = float(gaps[gaps <= percentile].mean())
        ratio = truncated_mean / percentile
        if ratio <= 0.0:
            raise ValueError("the exponential fit needs positive gaps")
        if ratio >= 0.5:
            return TimeNormalization(unit_rate, 1.0 / truncated_mean)
        low, high = 1e-12, max(2.0, 2.0 / ratio)
        for _ in range(100):
            middle = 0.5 * (low + high)
            if cls._truncated_mean_ratio(middle) > ratio:
                low = middle
            else:
                high = middle
        return TimeNormalization(unit_rate, 0.5 * (low + high) / percentile)

    @staticmethod
    def transform(sequence: EventSequence, normalization: TimeNormalization) -> EventSequence:
        origin = float(sequence.times[0])
        times = (sequence.times - origin) * normalization.rate
        horizon = max(
            (float(sequence.horizon) - origin) * normalization.rate, float(times[-1]), 1e-08
        )
        return EventSequence(times, sequence.marks.copy(), horizon)


PACKED_EVENTS = "events.parquet"


def read_columns(directory: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    path = directory / PACKED_EVENTS
    frame = pd.read_parquet(path)
    missing = set(columns).difference(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"{path} is empty or lacks columns {sorted(missing)}")
    return frame.loc[:, columns]


def sequence(times, marks, horizon: float | None = None) -> EventSequence:
    """One sequence sorted stably by time; without a horizon it ends at its last event."""
    times = np.asarray(times, dtype=np.float64).reshape(-1).copy()
    marks = np.asarray(marks, dtype=np.int64).reshape(-1).copy()
    order = np.argsort(times, kind="stable")
    times, marks = times[order], marks[order]
    return EventSequence(times, marks, float(times[-1]) if horizon is None else horizon)


def mark_count(sequences) -> int:
    observed = {int(mark) for item in sequences for mark in item.marks}
    if not observed or min(observed) < 0:
        raise ValueError("marks must be non-negative")
    return max(observed) + 1


class SyntheticReader:
    """Synthetic data: one row per sequence with its true class label and horizon."""

    def read(self, directory: Path) -> DatasetSource:
        frame = read_columns(directory, ("source_id", "label", "horizon", "times", "marks"))
        frame = frame.sort_values("source_id", kind="stable")
        labels = frame["label"].to_numpy(dtype=np.int64)
        source_ids = frame["source_id"].to_numpy(dtype=np.int64)
        if not np.array_equal(source_ids, np.arange(1, len(labels) + 1, dtype=np.int64)):
            raise ValueError(f"{directory.name}: source ids must be contiguous and one-based")
        sequences = tuple(
            sequence(row.times, row.marks, float(row.horizon))
            for row in frame.itertuples(index=False)
        )
        return DatasetSource(
            directory.name,
            len(np.unique(labels)),
            mark_count(sequences),
            sequences,
            labels,
            source_ids,
        )


class RealReader:
    """Real data without labels, split by its source into train, validation and test.

    With `duplicated_holdout` the validation and test parts of the source are the same sequences
    (Retweet, Amazon): they are permuted with the split seed and cut into two disjoint halves.
    """

    SPLITS = ("train", "val", "test")

    def __init__(self, duplicated_holdout: bool, split_seed: int) -> None:
        self.duplicated_holdout, self.split_seed = duplicated_holdout, split_seed

    def _parts(self, directory: Path) -> list[list[EventSequence]]:
        frame = read_columns(directory, ("split", "source_id", "times", "marks"))
        if set(frame["split"].astype(str)) != set(self.SPLITS):
            raise ValueError("a real dataset must contain train, val and test")
        parts = []
        for split in self.SPLITS:
            rows = frame.loc[frame["split"] == split].sort_values("source_id", kind="stable")
            if rows["source_id"].duplicated().any():
                raise ValueError(f"{split} has repeated source ids")
            parts.append([sequence(row.times, row.marks) for row in rows.itertuples(index=False)])
        return parts

    def _halved_holdout(self, parts):
        train, validation, test = parts
        same = len(validation) == len(test) and all(
            np.array_equal(a.times, b.times) and np.array_equal(a.marks, b.marks)
            for a, b in zip(validation, test)
        )
        if not same:
            raise ValueError("validation and test are not exact duplicates")
        holdout = len(train) + np.random.RandomState(self.split_seed).permutation(len(validation))
        half = len(validation) // 2
        split = (
            np.arange(len(train), dtype=np.int64),
            holdout[:half].astype(np.int64),
            holdout[half:].astype(np.int64),
        )
        return train + validation, split

    @staticmethod
    def _source_split(parts):
        sizes = np.cumsum([0] + [len(part) for part in parts])
        split = tuple(np.arange(sizes[i], sizes[i + 1], dtype=np.int64) for i in range(3))
        return [item for part in parts for item in part], split

    def read(self, directory: Path, n_classes: int) -> DatasetSource:
        parts = self._parts(directory)
        sequences, split = (
            self._halved_holdout(parts) if self.duplicated_holdout else self._source_split(parts)
        )
        total = len(sequences)
        return DatasetSource(
            directory.name,
            n_classes,
            mark_count(sequences),
            tuple(sequences),
            np.full(total, -1, dtype=np.int64),
            np.arange(total, dtype=np.int64),
            split,
        )


SPLIT_SEED = 42


@dataclass(frozen=True)
class RealDataset:
    """Location of a real dataset under the data root and the form of its source split."""

    directory: str
    duplicated_holdout: bool


REAL_DATASETS = {
    "retweet": RealDataset("retweet", True),
    "amazon": RealDataset("amazon", True),
    # StackOverflow with one representative of every repeated history (leakage-free split)
    "so": RealDataset("real_unique_20260908/so", False),
}


class EventDataModule:
    """Read a dataset, split it, fit the time normalization on train and apply it to all."""

    def __init__(self, root: Path, split_seed: int = SPLIT_SEED) -> None:
        self.root, self.split_seed = Path(root), split_seed

    def _read(self, name: str, n_classes: int) -> DatasetSource:
        if name in REAL_DATASETS:
            real = REAL_DATASETS[name]
            reader = RealReader(real.duplicated_holdout, self.split_seed)
            return reader.read(self.root / real.directory, n_classes)
        return SyntheticReader().read(self.root / name)

    def _random_split(self, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Seeded 80 / 10 / 10 split of the synthetic data."""
        indices = np.arange(size, dtype=np.int64)
        np.random.RandomState(self.split_seed).shuffle(indices)
        train_end = int(0.8 * size)
        validation_end = train_end + int(0.1 * size)
        return indices[:train_end], indices[train_end:validation_end], indices[validation_end:]

    def prepare(self, name: str, n_classes: int = 1) -> PreparedDataset:
        """`n_classes` is the number of clusters assumed for unlabeled real data."""
        source = self._read(name, n_classes)
        split = source.fixed_split or self._random_split(len(source.sequences))
        normalization = P99TimeNormalizer.fit(tuple(source.sequences[int(i)] for i in split[0]))
        sequences = tuple(
            P99TimeNormalizer.transform(item, normalization) for item in source.sequences
        )
        parts = [
            DatasetPartition(
                tuple(sequences[int(i)] for i in indices),
                source.labels[indices],
                source.source_ids[indices],
            )
            for indices in split
        ]
        return PreparedDataset(source.name, source.n_classes, source.n_marks, DatasetSplit(*parts))
