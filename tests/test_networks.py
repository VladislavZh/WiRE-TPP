import math
import unittest

import numpy as np
import torch

from wire_tpp.data import EventSequence
from wire_tpp.networks import BACKBONES, create_network, create_prototype_network
from wire_tpp.networks.quadrature import GaussLegendre, StratifiedUniform, graded_quadrature

MARKS = 3


def sequences(last_mark: int = 2) -> tuple[EventSequence, ...]:
    """Two sequences; the first has a pair of simultaneous events."""
    tied = EventSequence(
        np.array([0.0, 0.4, 0.4, 1.1, 1.7]), np.array([0, 1, 2, 0, last_mark]), 2.0
    )
    plain = EventSequence(np.array([0.0, 0.3, 0.9]), np.array([2, 0, 1]), 1.5)
    return tied, plain


def trace_of(network, items):
    network.eval()
    with torch.no_grad():
        return network(items)


class NetworkContract(unittest.TestCase):
    def networks(self):
        for backbone in BACKBONES:
            with self.subTest(backbone=backbone):
                yield create_network(backbone, MARKS, graded_quadrature(), seed=0)

    def test_one_positive_rate_per_event_type(self):
        for network in self.networks():
            trace = trace_of(network, sequences())
            self.assertEqual(trace.event_rates.shape, (8, MARKS))
            self.assertEqual(trace.integral_rates.shape[1], MARKS)
            self.assertTrue((trace.event_rates > 0).all() and (trace.integral_rates > 0).all())

    def test_integration_weights_cover_the_horizon(self):
        for network in self.networks():
            trace = trace_of(network, sequences())
            covered = torch.zeros(2).index_add(0, trace.integral_paths, trace.integral_weights)
            np.testing.assert_allclose(covered.numpy(), [2.0, 1.5], rtol=1e-5)

    def test_simultaneous_events_see_the_same_history(self):
        for network in self.networks():
            trace = trace_of(network, sequences())
            torch.testing.assert_close(trace.event_rates[1], trace.event_rates[2])

    def test_rates_do_not_depend_on_later_events(self):
        for network in self.networks():
            before = trace_of(network, sequences(last_mark=2)).event_rates
            after = trace_of(network, sequences(last_mark=1)).event_rates
            torch.testing.assert_close(before, after)

    def test_prototype_network_has_as_many_outputs_as_prototypes(self):
        for backbone in BACKBONES:
            with self.subTest(backbone=backbone):
                network = create_prototype_network(backbone, MARKS, 7, graded_quadrature(), seed=0)
                self.assertEqual(trace_of(network, sequences()).event_rates.shape, (8, 7))

    def test_same_seed_same_network(self):
        for backbone in BACKBONES:
            first, second = (
                create_network(backbone, MARKS, graded_quadrature(), 3) for _ in range(2)
            )
            for a, b in zip(first.parameters(), second.parameters()):
                self.assertTrue(torch.equal(a, b))


class Quadrature(unittest.TestCase):
    lengths = torch.tensor([0.5, 2.0], dtype=torch.float64)

    def integral_of_decay(self, rule) -> torch.Tensor:
        points = rule.points(self.lengths)
        return (points.weights * torch.exp(-3.0 * points.elapsed)).sum(1)

    def test_gauss_legendre_plain_and_graded_integrate_a_decay(self):
        exact = (1.0 - torch.exp(-3.0 * self.lengths)) / 3.0
        for rule in (GaussLegendre(16), GaussLegendre(16, power=2), GaussLegendre(64)):
            torch.testing.assert_close(self.integral_of_decay(rule), exact, rtol=1e-9, atol=0)

    def test_graded_nodes_gather_at_the_interval_start(self):
        plain, graded = GaussLegendre(16), GaussLegendre(16, power=2)
        self.assertLess(np.median(graded.unit_points), np.median(plain.unit_points))

    def test_stratified_points_are_fresh_and_one_per_stratum(self):
        rule = StratifiedUniform(strata=8, seed=5)
        first, second = rule.points(self.lengths), rule.points(self.lengths)
        self.assertFalse(torch.equal(first.elapsed, second.elapsed))
        strata = torch.floor(first.elapsed / self.lengths[:, None] * 8).long()
        self.assertTrue(torch.equal(strata, torch.arange(8).expand(2, 8)))
        torch.testing.assert_close(first.weights.sum(1), self.lengths)
        self.assertLess(
            abs(float(self.integral_of_decay(rule)[0]) - (1 - math.exp(-1.5)) / 3), 0.01
        )


if __name__ == "__main__":
    unittest.main()
