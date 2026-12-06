"""Command line: train a model of the paper, generate the synthetic data, build the tables."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

from wire_tpp.networks import BACKBONES
from wire_tpp.protocols import MODELS, build_trainer, paper_settings
from wire_tpp.seeds import make_deterministic
from wire_tpp.synthetic import PrototypeDesign, write_dataset
from wire_tpp.tables import BASELINES, PaperTables, RunIndex, run_name


def _train(args) -> None:
    make_deterministic(args.gpu_fraction)
    settings = paper_settings(args.dataset, args.seed, args.backbone, args.model)
    if args.steps:
        settings = replace(settings, steps=args.steps)
    if args.validate_every:
        settings = replace(settings, validate_every=args.validate_every)
    output = args.output or args.runs / run_name(args.model, args.backbone, args.dataset, args.seed)
    result = build_trainer(settings, args.data, output, args.device).fit()
    print(json.dumps(dict(run=str(output), test=result["test"]), indent=1), flush=True)


def _baseline(args) -> None:
    from wire_tpp.baselines.runner import run_baseline

    result = run_baseline(args.method, args.dataset, args.seed, args.data, args.runs, args.device)
    print(json.dumps(result["test"], indent=1), flush=True)


def _generate(args) -> None:
    manifest = write_dataset(args.output, PrototypeDesign(dataset_name=args.output.name))
    print(json.dumps(manifest["event_count"], indent=1), flush=True)


def _tables(args) -> None:
    index = RunIndex.from_file(args.index) if args.index else RunIndex(args.runs)
    tables = PaperTables(index).build()
    print(PaperTables.report(tables), flush=True)
    args.output.write_text(json.dumps(tables, indent=1), encoding="utf-8")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train the mixture or a network without clusters")
    train.add_argument("--dataset", required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--backbone", choices=BACKBONES, required=True)
    train.add_argument("--model", choices=MODELS, default="full")
    train.add_argument("--steps", type=int, help="optimizer steps, if not the paper's")
    train.add_argument("--validate-every", type=int, help="steps between validations")
    train.add_argument("--data", type=Path, default=Path("data"))
    train.add_argument("--runs", type=Path, default=Path("runs/wire_tpp"))
    train.add_argument("--output", type=Path, help="run directory (default: under --runs)")
    train.add_argument("--device", default="cuda")
    train.add_argument("--gpu-fraction", type=float, help="memory share when two jobs share a card")
    train.set_defaults(run=_train)

    if find_spec("wire_tpp.baselines"):  # the baselines are an optional part of the package
        baseline = commands.add_parser("baseline", help="run a clustering baseline")
        baseline.add_argument("--method", choices=BASELINES, required=True)
        baseline.add_argument("--dataset", required=True)
        baseline.add_argument("--seed", type=int, required=True)
        baseline.add_argument("--data", type=Path, default=Path("data"))
        baseline.add_argument("--runs", type=Path, default=Path("runs/wire_tpp/baselines"))
        baseline.add_argument("--device", default="cpu")
        baseline.set_defaults(run=_baseline)

    generate = commands.add_parser("generate", help="generate the heterogeneous synthetic data")
    generate.add_argument("--output", type=Path, required=True)
    generate.set_defaults(run=_generate)

    tables = commands.add_parser("tables", help="tables of the paper from finished runs")
    tables.add_argument("--runs", type=Path, default=Path("runs/wire_tpp"))
    tables.add_argument("--index", type=Path, help="a file that says where the runs are kept")
    tables.add_argument("--output", type=Path, default=Path("paper_tables.json"))
    tables.set_defaults(run=_tables)
    return root


def main() -> None:
    args = parser().parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
