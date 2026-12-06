import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from wire_tpp import cli
from wire_tpp.protocols import HETEROGENEOUS, REAL, SYNTHETIC, paper_settings
from wire_tpp.seeds import stream_seed
from wire_tpp.tables import RealTable, RunIndex, rate_with_interval, run_name, summary


class PaperSettings(unittest.TestCase):
    def test_every_budget_ends_on_a_validation(self):
        for task in (*SYNTHETIC.values(), *REAL.values()):
            self.assertEqual(task.steps % task.validate_every, 0)

    def test_synthetic_tasks_validate_after_every_epoch(self):
        k5, proto = paper_settings("K5_C5", 0, "cotic"), paper_settings(HETEROGENEOUS, 0, "cotic")
        self.assertEqual((k5.steps, k5.validate_every), (30 * 1600 // 32, 1600 // 32))
        self.assertEqual((proto.steps, proto.validate_every), (30 * 1280 // 32, 1280 // 32))

    def test_model_without_effects_gets_a_prototype_per_cluster_and_type(self):
        settings = paper_settings(HETEROGENEOUS, 0, "cotic", "none")
        self.assertEqual((settings.model, settings.clusters, settings.prototypes), ("none", 4, 20))
        self.assertIsNone(paper_settings(HETEROGENEOUS, 0, "cotic").prototypes)

    def test_transformer_time_scalars_get_their_own_rate_on_the_heterogeneous_task(self):
        self.assertEqual(paper_settings(HETEROGENEOUS, 0, "rothp").time_scalar_lr, 1e-2)
        self.assertIsNone(paper_settings(HETEROGENEOUS, 0, "cotic").time_scalar_lr)
        self.assertIsNone(paper_settings("K5_C5", 0, "rothp").time_scalar_lr)

    def test_real_data_runs_within_memory_limits(self):
        retweet = paper_settings("retweet", 1, "cotic")
        budget = (retweet.steps, retweet.validate_every, retweet.path_batch)
        self.assertEqual(budget, (60 * 256, 256, 16))
        self.assertEqual(paper_settings("retweet", 1, "rothp").path_batch, 32)
        so = paper_settings("so", 1, "rothp", "no_matrix")
        self.assertEqual((so.model, so.draw_budget, so.move_draw_chunk), ("no_matrix", 1e8, 32))

    def test_network_without_clusters_is_a_real_data_model(self):
        plain = paper_settings("amazon", 2, "rothp", "plain")
        self.assertEqual((plain.clusters, plain.steps, plain.path_batch), (1, 60 * 128, 8))
        with self.assertRaises(ValueError):
            paper_settings("K5_C5", 0, "cotic", "plain")


class Streams(unittest.TestCase):
    def test_a_stream_is_named_by_its_whole_key(self):
        self.assertEqual(stream_seed(3, "epoch", 4), stream_seed(3, "epoch", 4))
        seeds = {
            stream_seed(3, "epoch", 4),
            stream_seed(3, "epoch", 5),
            stream_seed(4, "epoch", 4),
            stream_seed(3, "move batches", 4),
        }
        self.assertEqual(len(seeds), 4)
        self.assertTrue(all(0 <= seed < 2**63 for seed in seeds))


class Statistics(unittest.TestCase):
    def test_summary_over_the_values_that_are_present(self):
        self.assertEqual(summary([1.0, 2.0, None, 3.0]), dict(mean=2.0, std=1.0, n=3))
        self.assertEqual(summary([4.0]), dict(mean=4.0, std=None, n=1))
        self.assertEqual(summary([None, math.nan]), dict(mean=None, std=None, n=0))

    def test_interval_is_around_the_ratio_of_sums(self):
        rng = np.random.default_rng(0)
        totals, exposures = rng.normal(2.0, 1.0, 200), rng.uniform(1.0, 3.0, 200)
        rate = rate_with_interval(totals, exposures, draws=2000)
        self.assertAlmostEqual(rate["value"], totals.sum() / exposures.sum())
        self.assertLess(rate["ci95"][0], rate["value"])
        self.assertGreater(rate["ci95"][1], rate["value"])


def finished_run(directory: Path, log_likelihood, first_group=None) -> None:
    directory.mkdir(parents=True)
    scores = dict(source_ids=[1, 2, 3], horizons=[1.0, 2.0, 1.0], log_likelihood=log_likelihood)
    if first_group is not None:
        scores["first_group_log_rate"] = first_group
    (directory / "selected_test_path_scores.json").write_text(json.dumps(scores))
    (directory / "result.json").write_text("{}")


class Tables(unittest.TestCase):
    def test_runs_are_found_by_name_or_where_they_were_placed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            finished_run(root / "runs" / run_name("full", "cotic", "amazon", 0), [0, 0, 0])
            finished_run(root / "elsewhere", [0, 0, 0])
            (root / "runs" / run_name("full", "cotic", "amazon", 2)).mkdir()
            located = {run_name("full", "cotic", "amazon", 1): str(root / "elsewhere")}
            index = RunIndex(root / "runs", located)
            found = [index.model_run("full", "cotic", "amazon", seed) for seed in range(3)]
        self.assertEqual(found[0].name, "full_cotic_amazon_s0")
        self.assertEqual(found[1].name, "elsewhere")
        self.assertIsNone(found[2])

    def test_gain_compares_scores_given_the_first_events(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            finished_run(root / run_name("full", "cotic", "amazon", 0), [-1.0, -2.0, -1.0])
            finished_run(
                root / run_name("plain", "cotic", "amazon", 0), [-1.0, -3.0, -2.0], [1.0, 0.0, 0.0]
            )
            row = RealTable(RunIndex(root), seeds=(0, 1), draws=200).build()["amazon_cotic"]
        self.assertEqual(row["full"], dict(mean=1.0, std=None, n=1))
        self.assertEqual(row["plain"]["mean"], 7.0 / 4.0)
        self.assertEqual((row["gain"]["seeds"], row["gain"]["value"]), ([0], 3.0 / 4.0))
        self.assertEqual(row["matrix_gain"], dict(seeds=[]))

    def test_command_reads_the_runs_directory_when_no_index_is_given(self):
        with tempfile.TemporaryDirectory() as directory:
            runs, output = Path(directory) / "runs", Path(directory) / "tables.json"
            finished_run(runs / run_name("full", "cotic", "amazon", 0), [-1.0, -2.0, -1.0])
            command = ["wire-tpp", "tables", "--runs", str(runs), "--output", str(output)]
            with mock.patch("sys.argv", command), contextlib.redirect_stdout(io.StringIO()):
                cli.main()
            tables = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(tables["real"]["amazon_cotic"]["full"], dict(mean=1.0, std=None, n=1))
        self.assertEqual(tables["real"]["retweet_cotic"]["full"]["n"], 0)


if __name__ == "__main__":
    unittest.main()
