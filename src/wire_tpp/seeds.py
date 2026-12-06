"""Reproducibility: every random stream of a run is derived from the seed of the run and the
purpose of the stream, and the GPU arithmetic is deterministic, so a run repeats bit for bit."""

from __future__ import annotations

import os
import zlib

import numpy as np
import torch


def stream_seed(*key: int | str) -> int:
    """A seed for the stream named by `key`, e.g. (run seed, "epoch", 3): streams with different
    keys are independent, the same key always gives the same stream."""
    entropy = [zlib.crc32(part.encode()) if isinstance(part, str) else int(part) for part in key]
    return int(np.random.SeedSequence(entropy).generate_state(1, np.uint64)[0] >> 1)


def make_deterministic(gpu_fraction: float | None = None) -> None:
    """Call before the first CUDA operation. `gpu_fraction` caps the memory of this process, so
    two jobs can share a card: past its share an allocation fails (and the model retries in
    chunks of draws) instead of spilling into slow shared memory."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    if gpu_fraction and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(gpu_fraction))
