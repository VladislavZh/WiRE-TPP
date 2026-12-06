"""The checkpoint of a run: enough to continue it exactly."""

from __future__ import annotations

from pathlib import Path

import torch

from wire_tpp.files import write_torch


class Checkpoint:
    """One file, rewritten after every validation. It holds whatever state the trainer gives it
    (model, optimizer, random streams, progress) and the settings of the run; a run with other
    settings refuses to continue from it. A finished run also leaves `selected.pt` next to it:
    the model state its result was computed with."""

    def __init__(self, path: Path, settings: dict) -> None:
        self.path, self.settings = Path(path), settings

    def save(self, **state) -> None:
        write_torch(self.path, dict(settings=self.settings, **state))

    def load(self) -> dict | None:
        """The saved state, or None when the run has not been checkpointed yet."""
        if not self.path.exists():
            return None
        saved = torch.load(self.path, map_location="cpu", weights_only=False)
        if saved.pop("settings") != self.settings:
            raise ValueError(f"{self.path} belongs to a run with other settings")
        return saved

    def save_selected(self, selected: dict) -> None:
        write_torch(self.path.with_name("selected.pt"), selected)
