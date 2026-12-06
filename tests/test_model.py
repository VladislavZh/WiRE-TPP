import math
import unittest
from unittest import mock

import numpy as np
import torch

import wire_tpp.model
from wire_tpp.data import EventSequence
from wire_tpp.likelihood import (
    INTENSITY_FLOOR,
    PathTerms,
    integrate_scales,
    point_process_log_likelihood,
)
from wire_tpp.model import PlainTPP, WireTPP, random_start
from wire_tpp.networks import create_network, create_prototype_network
from wire_tpp.networks.quadrature import graded_quadrature
from wire_tpp.wishart import omega_from_raw, principal_root, raw_from_omega, sample_wishart

MARKS, PROTOTYPES, CLUSTERS = 3, 4, 2


def sequences() -> tuple[EventSequence, ...]:
    """The first sequence starts with two simultaneous events."""
    tied = EventSequence(np.array([0.0, 0.0, 0.5, 1.2]), np.array([0, 1, 2, 2]), 2.0)
    plain = EventSequence(np.array([0.0, 0.3, 0.9]), np.array([2, 0, 1]), 1.5)
    return tied, plain


def model_of(variant: str = "full", draws: int = 8, budget=None, clusters=CLUSTERS, seed=0):
    network = create_prototype_network("rothp", MARKS, PROTOTYPES, graded_quadrature(), seed)
    model = WireTPP(network, clusters, seed, variant, budget)
    if variant != "none":
        model.train_draws = model.eval_draws = draws
    return model


def spd(size: int, seed: int) -> torch.Tensor:
    factor = torch.randn(
        size, size, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)
    )
    return factor @ factor.T + size * torch.eye(size, dtype=torch.float64)


class MatrixEffect(unittest.TestCase):
    def test_principal_root_squares_to_the_matrix(self):
        matrix = spd(4, 0)
        root = principal_root(matrix)
        torch.testing.assert_close(root @ root, matrix)
        torch.testing.assert_close(root, root.T)

    def test_principal_root_gradient(self):
        def of_symmetric(raw):
            return principal_root(0.5 * (raw + raw.T))

        self.assertTrue(torch.autograd.gradcheck(of_symmetric, spd(3, 1).requires_grad_()))

    def test_wishart_draws_have_the_given_mean(self):
        mean = spd(3, 2).float() / 3
        generator = torch.Generator().manual_seed(0)
        draws = sample_wishart(mean, torch.tensor(9.0), 20000, generator)
        torch.testing.assert_close(draws.mean(0), mean, rtol=0.05, atol=0.02)

    def test_omega_parametrization_inverts_and_has_trace_c(self):
        omega = spd(4, 3)
        omega = 4 * omega / omega.trace()
        recovered = omega_from_raw(raw_from_omega(omega))
        torch.testing.assert_close(recovered, omega, rtol=1e-6, atol=1e-6)
        self.assertAlmostEqual(float(recovered.trace()), 4.0, places=5)


class ScaleEffects(unittest.TestCase):
    events = torch.tensor([[[0.3]]], dtype=torch.float64)
    compensators = torch.tensor([[[[1.7, 0.4]]]], dtype=torch.float64)
    counts = torch.tensor([[3.0, 1.0]], dtype=torch.float64)

    def brute_force(self, a: float, b: float) -> float:
        """The u_c in closed form and the integral over g on a fine grid of log g."""
        x = np.linspace(-14.0, 7.0, 400001)
        g, n, m = np.exp(x), self.counts.numpy()[0], self.compensators.numpy()[0, 0, 0]
        log_density = a * math.log(a) - math.lgamma(a) + (a - 1) * x - a * g
        log_u = sum(
            b * math.log(b)
            + math.lgamma(b + n_c)
            - math.lgamma(b)
            - (b + n_c) * np.log(b + g * m_c)
            for n_c, m_c in zip(n, m, strict=True)
        )
        integrand = np.exp(log_density + n.sum() * x + log_u + x)
        return 0.3 + math.log(np.trapezoid(integrand, x))

    def test_matches_brute_force_integration(self):
        for a, b in ((2.5, 0.7), (0.3, 4.0), (30.0, 30.0)):
            log_a, log_b = (torch.tensor([math.log(v)], dtype=torch.float64) for v in (a, b))
            value = integrate_scales(self.events, self.compensators, self.counts, log_a, log_b)
            self.assertAlmostEqual(float(value), self.brute_force(a, b), places=7)

    def test_large_shapes_switch_the_effects_off(self):
        log_shape = torch.tensor([math.log(5e4)], dtype=torch.float64)
        value = integrate_scales(self.events, self.compensators, self.counts, log_shape, log_shape)
        self.assertAlmostEqual(float(value), 0.3 - 2.1, places=3)


class LikelihoodTerms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        network = create_prototype_network("rothp", MARKS, PROTOTYPES, graded_quadrature(), seed=0)
        network.eval()
        with torch.no_grad():
            cls.trace = network(sequences())
        generator = torch.Generator().manual_seed(0)
        cls.eta = torch.softmax(
            torch.randn(2, CLUSTERS, 5, MARKS, PROTOTYPES, generator=generator), -1
        )
        cls.roots = torch.randn(2, CLUSTERS, 5, MARKS, MARKS, generator=generator)

    def test_first_event_group_is_not_counted(self):
        self.assertEqual(PathTerms(self.trace, MARKS).counts.tolist(), [[0, 0, 2], [1, 1, 0]])

    def test_zero_weight_of_the_matrix_gives_the_plain_terms(self):
        terms = PathTerms(self.trace, MARKS)
        mixed = terms.mixed(self.eta, self.roots, torch.zeros(CLUSTERS))
        for with_matrix, plain in zip(mixed, terms.plain(self.eta), strict=True):
            torch.testing.assert_close(with_matrix, plain)

    def test_identity_matrix_gives_the_plain_terms(self):
        terms = PathTerms(self.trace, MARKS)
        identity = torch.eye(MARKS).expand_as(self.roots)
        mixed = terms.mixed(self.eta, identity, torch.tensor([0.3, 0.9]))
        for with_matrix, plain in zip(mixed, terms.plain(self.eta), strict=True):
            torch.testing.assert_close(with_matrix, plain, rtol=1e-5, atol=1e-6)


class ClusterLaws(unittest.TestCase):
    def test_random_start_is_in_domain(self):
        start = random_start(3, MARKS, PROTOTYPES, torch.Generator().manual_seed(4))
        self.assertEqual(start["logit_mix"].shape, (3, MARKS, PROTOTYPES))
        self.assertTrue(((start["alpha"] >= 0) & (start["alpha"] <= 1)).all())
        traces = omega_from_raw(start["raw_omega"]).diagonal(dim1=-2, dim2=-1).sum(-1)
        torch.testing.assert_close(traces, torch.full((3,), 3.0))

    def test_models_start_alike_with_the_same_seed_only(self):
        first, second, other = model_of(seed=4), model_of(seed=4), model_of(seed=5)
        for a, b in zip(first.parameters(), second.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(first.logit_mix, other.logit_mix))
        self.assertFalse(torch.equal(first.raw_omega, other.raw_omega))

    def test_a_variant_does_not_train_the_laws_it_does_not_use(self):
        def trained(model) -> set[str]:
            return {name for name, p in model.named_parameters() if p.requires_grad}

        full, no_matrix, none = (trained(model_of(v)) for v in ("full", "no_matrix", "none"))
        self.assertEqual(full - no_matrix, {"raw_omega", "log_nu_excess", "alpha"})
        self.assertEqual(no_matrix - none, {"log_kappa", "log_a", "log_b"})
        self.assertLessEqual({"mixture_logits", "logit_mix"}, none)
        self.assertEqual(float(model_of("no_matrix").alpha.abs().sum()), 0.0)

    def test_merge_and_split_moves_weight_and_copies_the_laws(self):
        model = model_of(clusters=3)
        model.merge_and_split(absorbed=0, into=1, split=2)
        torch.testing.assert_close(model.log_weights().exp(), torch.tensor([1 / 6, 2 / 3, 1 / 6]))
        for parameter in model.cluster_parameters():
            self.assertTrue(torch.equal(parameter[0], parameter[2]))

    def test_projection_returns_the_laws_to_their_domains(self):
        model = model_of()
        with torch.no_grad():
            model.alpha.copy_(torch.tensor([-0.5, 1.5]))
            model.log_a.fill_(100.0)
        model.project()
        self.assertEqual(model.alpha.tolist(), [0.0, 1.0])
        self.assertAlmostEqual(float(model.log_a.detach().exp()[0]), 5e4, delta=1.0)


class Scores(unittest.TestCase):
    def test_evaluation_repeats_and_training_takes_fresh_draws(self):
        model = model_of()
        with torch.no_grad():
            model.eval()
            first, second = model(sequences()), model(sequences())
            self.assertEqual(first.shape, (2, CLUSTERS))
            self.assertTrue(torch.equal(first, second))
            model.train()
            first, second = model(sequences()), model(sequences())
            self.assertFalse(torch.equal(first, second))
            self.assertEqual(model.stream_state(), dict(training_calls=2))

    def test_stream_state_repeats_the_training_draws(self):
        model = model_of().train()
        with torch.no_grad():
            model(sequences())
            state = model.stream_state()
            first = model(sequences())
            model.load_stream_state(state)
            self.assertTrue(torch.equal(first, model(sequences())))

    def test_more_evaluation_draws_inside_the_block_only(self):
        model = model_of().eval()
        with torch.no_grad():
            usual = model(sequences())
            with model.evaluation_draws(64):
                self.assertFalse(torch.equal(usual, model(sequences())))
            self.assertTrue(torch.equal(usual, model(sequences())))

    def test_recomputed_chunks_of_draws_give_the_same_scores_and_gradients(self):
        def stored(function, enabled, *inputs):
            return function(*inputs)

        outcomes = []
        for recompute in (True, False):
            model = model_of(budget=1500).train()
            trace = model.network(sequences())
            self.assertLess(model._chunk_size(trace, None), 8)
            with mock.patch.object(
                wire_tpp.model,
                "_checkpointed",
                wire_tpp.model._checkpointed if recompute else stored,
            ):
                score = model.cluster_scores(trace).sum()
                score.backward()
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            outcomes.append([score.detach(), *gradients])
        self.assertGreater(len(outcomes[0]), 10)
        for recomputed, kept in zip(*outcomes, strict=True):
            torch.testing.assert_close(recomputed, kept, rtol=1e-5, atol=1e-7)

    def test_without_effects_it_is_a_mixture_of_plain_processes(self):
        model = model_of("none").eval()
        with torch.no_grad():
            trace = model.network(sequences())
            scores = model.cluster_scores(trace)
            weights = torch.softmax(model.logit_mix, -1)  # (K, C, L)
            expected = torch.zeros(2, CLUSTERS)
            later = trace.event_times > 0.0  # both sequences start at time zero
            for k in range(CLUSTERS):
                rates = trace.event_rates @ weights[k].T + INTENSITY_FLOOR  # (E, C)
                own = rates[torch.arange(len(rates)), trace.event_marks].log()
                expected[:, k] += torch.zeros(2).index_add(0, trace.event_paths[later], own[later])
                integral = (trace.integral_rates @ weights[k].T + INTENSITY_FLOOR).sum(1)
                expected[:, k] -= torch.zeros(2).index_add(
                    0, trace.integral_paths, trace.integral_weights * integral
                )
        torch.testing.assert_close(scores, expected, rtol=1e-5, atol=1e-5)


class NetworkWithoutClusters(unittest.TestCase):
    def test_scores_are_the_point_process_likelihood_of_the_outputs(self):
        model = PlainTPP(create_network("cotic", MARKS, graded_quadrature(), seed=0)).eval()
        with torch.no_grad():
            scores = model(sequences())
            trace = model.network(sequences())
        self.assertEqual(scores.shape, (2, 1))
        torch.testing.assert_close(scores[:, 0], point_process_log_likelihood(trace))
        self.assertEqual(model.log_weights().tolist(), [0.0])

    def test_first_group_rate_is_what_the_conditional_likelihood_leaves_out(self):
        model = PlainTPP(create_network("cotic", MARKS, graded_quadrature(), seed=0)).eval()
        with torch.no_grad():
            trace = model.network(sequences())
            rates = (trace.event_rates + INTENSITY_FLOOR).log()
        first = model.selected_extras(sequences())["first_group_log_rate"]
        # events 0 and 1 open the first sequence together, event 4 opens the second
        expected = [float(rates[0, 0] + rates[1, 1]), float(rates[4, 2])]
        np.testing.assert_allclose(first, expected, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
