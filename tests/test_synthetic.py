import unittest

import numpy as np

from wire_tpp.synthetic import (
    PrototypeDataset,
    PrototypeDesign,
    correlation_matrices,
    principal_root,
    sample_wishart,
)


def small_design(seed: int = 3) -> PrototypeDesign:
    return PrototypeDesign(seed=seed, paths_per_component=5, horizon=4.0)


class Design(unittest.TestCase):
    def test_correlation_matrices_are_positive_definite_with_unit_diagonal(self):
        for omega in correlation_matrices(5):
            np.testing.assert_allclose(omega, omega.T)
            np.testing.assert_allclose(np.diag(omega), 1.0)
            self.assertGreater(np.linalg.eigvalsh(omega).min(), 0.0)

    def test_mixing_means_lean_on_the_assigned_prototype(self):
        design = PrototypeDesign()
        means = design.mixing_means()
        np.testing.assert_allclose(means.sum(-1), 1.0)
        np.testing.assert_array_equal(means.argmax(-1), np.asarray(design.assignment))

    def test_wishart_mean_and_root(self):
        rng = np.random.default_rng(0)
        mean = correlation_matrices(5)[1]
        draws = np.stack([sample_wishart(rng, 12.0, mean) for _ in range(4000)])
        np.testing.assert_allclose(draws.mean(0), mean, atol=0.05)
        root = principal_root(draws[0])
        np.testing.assert_allclose(root @ root, draws[0], atol=1e-10)


class Generation(unittest.TestCase):
    def test_same_seed_same_dataset(self):
        first, second = (
            PrototypeDataset(small_design()).frame(),
            PrototypeDataset(small_design()).frame(),
        )
        self.assertTrue(
            first["times"].equals(second["times"]) and first["marks"].equals(second["marks"])
        )
        other = PrototypeDataset(small_design(seed=4)).frame()
        self.assertFalse(first["times"].equals(other["times"]))

    def test_sequences_are_labeled_ordered_and_inside_the_horizon(self):
        dataset = PrototypeDataset(small_design())
        frame = dataset.frame()
        self.assertEqual(frame["label"].tolist(), [k for k in range(4) for _ in range(5)])
        self.assertEqual(frame["source_id"].tolist(), list(range(1, 21)))
        for times, marks in zip(frame["times"], frame["marks"]):
            self.assertGreater(len(times), 0)
            self.assertTrue(np.all(np.diff(times) >= 0) and times[-1] <= 4.0)
            self.assertTrue(set(marks) <= set(range(5)))

    def test_true_effects_are_kept_for_every_sequence(self):
        effects = PrototypeDataset(small_design()).true_effects()
        self.assertEqual(effects["eta"].shape, (20, 5, 5))
        self.assertEqual(effects["w"].shape, (20, 5, 5))
        self.assertEqual(effects["u"].shape, (20, 5))
        np.testing.assert_allclose(effects["eta"].sum(-1), 1.0)


if __name__ == "__main__":
    unittest.main()
