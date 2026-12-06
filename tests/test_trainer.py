import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from tiny_data import NAME, write_tiny_dataset

from wire_tpp.evaluation import adjusted_rand_index, clustering_summary, purity
from wire_tpp.protocols import RunSettings, build_trainer
from wire_tpp.split_move import MoveConfig, SplitMove
from wire_tpp.split_scores import freed_cluster, two_group_cut
from wire_tpp.trainer import TrainConfig


class Metrics(unittest.TestCase):
    labels = np.array([0, 0, 0, 1, 1, 1, 2, 2])

    def test_a_relabeled_perfect_clustering_scores_one(self):
        renamed = np.array([2, 2, 2, 0, 0, 0, 1, 1])
        self.assertEqual(adjusted_rand_index(self.labels, renamed), 1.0)
        self.assertEqual(purity(self.labels, renamed), 1.0)

    def test_one_cluster_has_no_agreement_beyond_chance(self):
        single = np.zeros(8, dtype=int)
        self.assertEqual(adjusted_rand_index(self.labels, single), 0.0)
        self.assertEqual(purity(self.labels, single), 3 / 8)

    def test_unlabeled_data_has_no_scores(self):
        scores = clustering_summary(np.full(4, -1), np.full((4, 2), 0.5))
        self.assertEqual(scores, {"purity": -1.0, "ari": -1.0})


class Cut(unittest.TestCase):
    def test_two_separated_groups_are_cut_apart(self):
        rng = np.random.default_rng(0)
        features = np.concatenate([rng.normal(0, 0.1, (30, 4)), rng.normal(3, 0.1, (20, 4))])
        side = two_group_cut(features, np.random.default_rng(1))
        self.assertEqual(len(set(side[:30])), 1)
        self.assertEqual(len(set(side[30:])), 1)
        self.assertNotEqual(side[0], side[-1])

    def test_a_cluster_no_sequence_needs_is_freed(self):
        scores = torch.tensor([[-1.0, -9.0, -30.0], [-8.0, -1.0, -30.0], [-1.0, -7.0, -30.0]])
        freed, _, loss = freed_cluster(scores, torch.log(torch.tensor([0.4, 0.4, 0.2])))
        self.assertEqual(freed, 2)
        self.assertLess(loss, 1e-6)


class Budget(unittest.TestCase):
    def test_training_must_end_on_a_validation(self):
        with self.assertRaises(ValueError):
            TrainConfig(steps=10, validate_every=4, seed=0, path_batch=8)


def with_small_budgets(trainer):
    """Few draws and a move before the second validation on a small subset: the code paths of
    a real run."""
    trainer.model.train_draws, trainer.model.eval_draws = 8, 16
    config = MoveConfig(checks=(2,), subset=64, min_split_paths=4, draws=8)
    trainer.move = SplitMove(trainer, config)
    return trainer


class Interrupted(Exception):
    pass


def rows_without_timing(directory: Path) -> list[dict]:
    history = json.loads((directory / "history.json").read_text(encoding="utf-8"))["history"]
    for row in history:
        row.pop("seconds")
        row.get("split_move", {}).pop("seconds", None)
    return history


class MixtureRun(unittest.TestCase):
    """128 training sequences are four steps an epoch; twelve steps with a validation every
    three, so validations fall inside epochs too."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        write_tiny_dataset(cls.root)
        cls.settings = RunSettings(
            NAME, 0, "rothp", "full", steps=12, validate_every=3, path_batch=8, clusters=2
        )
        cls.result = cls.trainer("whole").fit()

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    @classmethod
    def trainer(cls, name: str):
        return with_small_budgets(build_trainer(cls.settings, cls.root, cls.root / name, "cpu"))

    def test_an_epoch_passes_over_the_training_sequences_once(self):
        trainer = self.trainer("epochs")
        self.assertEqual((trainer.steps_per_epoch, trainer.epochs), (4, 3))
        batches = trainer.epoch_batches(1)
        self.assertEqual([len(batch) for batch in batches], [32] * 4)
        np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(128))
        for again, batch in zip(self.trainer("epochs").epoch_batches(1), batches, strict=True):
            np.testing.assert_array_equal(again, batch)
        self.assertFalse(np.array_equal(trainer.epoch_batches(2)[0], batches[0]))

    def test_run_leaves_its_history_selection_and_test_scores(self):
        history = rows_without_timing(self.root / "whole")
        self.assertEqual([row["step"] for row in history], [0, 3, 6, 9, 12])
        self.assertEqual([row["epoch"] for row in history], [0.0, 0.75, 1.5, 2.25, 3.0])
        self.assertIsNone(history[0]["train_nll"])
        self.assertIn(history[2]["split_move"]["kept"], ("move", "stay"))
        self.assertEqual([i for i, row in enumerate(history) if "split_move" in row], [2])
        self.assertIn(self.result["best_step"], (0, 3, 6, 9, 12))
        self.assertEqual(self.result["completed_steps"], 12)
        self.assertTrue(np.isfinite(self.result["test"]["nll_per_exposure"]))
        self.assertAlmostEqual(sum(self.result["mixture_weights"]), 1.0, places=5)
        scores = json.loads((self.root / "whole/selected_test_path_scores.json").read_text())
        self.assertEqual(len(scores["log_likelihood"]), 16)
        validations = (self.root / "whole/validation_scores.csv").read_text().splitlines()
        self.assertEqual(len(validations), 1 + 5 * 16)

    def test_selected_state_is_the_one_of_least_validation_nll(self):
        history = rows_without_timing(self.root / "whole")
        best = min(history, key=lambda row: row["nll_per_exposure"])
        self.assertEqual(self.result["best_step"], best["step"])
        self.assertEqual(self.result["selection_validation_nll"], best["nll_per_exposure"])

    def test_finished_run_is_not_trained_again(self):
        self.assertEqual(self.trainer("whole").fit(), self.result)

    def continued_after_a_stop(self, name: str, checkpoint_written: bool) -> None:
        """Stop at the validation of step 6 (the middle of the second epoch, right after a
        merge-and-split move), before or after its checkpoint is written, and run again."""
        first = self.trainer(name)
        save = first.checkpoint.save

        def stop_at_step_six(**state):
            if state["steps"] == 6:
                if checkpoint_written:
                    save(**state)
                raise Interrupted
            save(**state)

        first.checkpoint.save = stop_at_step_six
        with self.assertRaises(Interrupted):
            first.fit()
        result = self.trainer(name).fit()
        whole, again = self.root / "whole", self.root / name
        self.assertEqual(rows_without_timing(again), rows_without_timing(whole))
        self.assertEqual(result["test"], self.result["test"])
        scores = "validation_scores.csv"
        self.assertEqual((again / scores).read_text(), (whole / scores).read_text())
        states = (
            torch.load(directory / "selected.pt", weights_only=False)["model"]
            for directory in (whole, again)
        )
        for (key, value), (_, continued) in zip(*(state.items() for state in states), strict=True):
            self.assertTrue(torch.equal(value, continued), key)

    def test_run_stopped_after_a_checkpoint_continues_exactly(self):
        self.continued_after_a_stop("stopped_after", checkpoint_written=True)

    def test_run_stopped_before_a_checkpoint_repeats_the_steps_since_the_last_one(self):
        self.continued_after_a_stop("stopped_before", checkpoint_written=False)

    def test_other_settings_do_not_continue_a_run(self):
        self.trainer("guarded").checkpoint.save(steps=0)
        other = RunSettings(
            NAME, 1, "rothp", "full", steps=12, validate_every=3, path_batch=8, clusters=2
        )
        with self.assertRaises(ValueError):
            build_trainer(other, self.root, self.root / "guarded", "cpu").fit()


class OtherModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        write_tiny_dataset(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_network_without_clusters_reports_the_rate_of_the_first_events(self):
        settings = RunSettings(NAME, 0, "cotic", "plain", steps=4, validate_every=2, path_batch=8)
        trainer = build_trainer(settings, self.root, self.root / "plain", "cpu")
        self.assertIsNone(trainer.move)
        result = trainer.fit()
        scores = json.loads((self.root / "plain/selected_test_path_scores.json").read_text())
        self.assertTrue(np.isfinite(result["test"]["nll_per_exposure"]))
        self.assertEqual(result["mixture_weights"], [1.0])
        self.assertEqual(len(scores["first_group_log_rate"]), 16)

    def test_mixture_without_random_effects_trains(self):
        settings = RunSettings(
            NAME,
            0,
            "cotic",
            "none",
            steps=4,
            validate_every=2,
            path_batch=8,
            clusters=2,
            prototypes=10,
        )
        trainer = build_trainer(settings, self.root, self.root / "none", "cpu")
        self.assertEqual((trainer.model.train_draws, trainer.model.network.outputs), (1, 10))
        result = trainer.fit()
        self.assertTrue(np.isfinite(result["test"]["nll_per_exposure"]))
        history = rows_without_timing(self.root / "none")
        self.assertLess(history[-1]["train_nll"], history[1]["train_nll"] + 1.0)


if __name__ == "__main__":
    unittest.main()
