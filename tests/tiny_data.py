"""A small labeled dataset from the generator of the paper, for tests that need real sequences."""

from __future__ import annotations

from pathlib import Path

from wire_tpp.synthetic import PrototypeDesign, write_dataset

NAME = "tiny_K4_C5"


def write_tiny_dataset(root: Path) -> PrototypeDesign:
    """160 short sequences of 4 clusters: 128 for training (four batches), 16 and 16 held out."""
    design = PrototypeDesign(dataset_name=NAME, seed=7, paths_per_component=40, horizon=3.0)
    write_dataset(Path(root) / NAME, design)
    return design
