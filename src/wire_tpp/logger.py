"""What a run writes down besides its checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from wire_tpp.data import DatasetPartition
from wire_tpp.evaluation import Evaluation
from wire_tpp.files import write_json


class RunLogger:
    """The files of a run directory:

    history.json
        one row per validation: step, training loss, validation scores, cluster laws, the move
    validation_scores.csv
        the log-likelihood of every validation sequence at every validation
    selected_<split>_path_scores.json
        per-sequence scores of the selected state, for paired comparisons between models
    result.json
        the selected state on validation and test; its presence marks the run finished
    """

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._continues = True  # until the first validation of this process is written

    def validation(
        self, history: list[dict], score: Evaluation, partition: DatasetPartition
    ) -> None:
        """Called after every validation with the whole history; its last row is the new one."""
        row = history[-1]
        write_json(self.directory / "history.json", dict(history=history))
        self._append_scores(row["step"], score, partition)
        print(
            f"step {row['step']} (epoch {row['epoch']:.2f}) validation nll "
            f"{row['nll_per_exposure']:.7f} ari {row['ari']:.4f} seconds {row['seconds']:.1f}",
            flush=True,
        )

    def _append_scores(self, step: int, score: Evaluation, partition: DatasetPartition) -> None:
        frame = pd.DataFrame(
            dict(
                step=step,
                source_id=partition.source_ids,
                horizon=[item.horizon for item in partition.sequences],
                log_likelihood=score.log_likelihood.numpy().astype(np.float64),
            )
        )
        path = self.directory / "validation_scores.csv"
        if self._continues and path.exists():
            # a continued run repeats the validations after its checkpoint: drop their old rows
            lines = path.read_bytes().splitlines(keepends=True)
            earlier = [line for line in lines[1:] if int(line.split(b",", 1)[0]) < step]
            path.write_bytes(b"".join(lines[:1] + earlier))
        frame.to_csv(path, mode="a", header=not path.exists(), index=False)
        self._continues = False

    def selected(
        self, split: str, score: Evaluation, partition: DatasetPartition, extra: dict
    ) -> None:
        record = dict(
            split=split,
            source_ids=[int(x) for x in partition.source_ids],
            horizons=[float(item.horizon) for item in partition.sequences],
            log_likelihood=score.log_likelihood.double().tolist(),
            **extra,
        )
        path = self.directory / f"selected_{split}_path_scores.json"
        path.write_text(json.dumps(record), encoding="utf-8")

    def finish(self, result: dict) -> None:
        write_json(self.directory / "result.json", result)

    def result(self) -> dict | None:
        """The result of a finished run, or None."""
        path = self.directory / "result.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
