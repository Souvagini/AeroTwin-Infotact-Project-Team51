import unittest

import torch
import torch.nn as nn

from scientific_ml.pinn.adaptive_collocation import (
    evaluate_candidate_residuals,
    adaptive_resample_collocation_points,
)


class SimpleTemperatureModel(nn.Module):
    """Analytical model with non-zero PDE residual."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def predict_temperature(self, coordinates):
        x = coordinates[:, 0:1]
        t = coordinates[:, 3:4]
        return self.scale * (x ** 2 + t)


class TestAdaptiveCollocation(unittest.TestCase):

    def setUp(self):
        self.model = SimpleTemperatureModel()
        self.existing = torch.rand(100, 4)

    def test_residual_evaluation_shape(self):
        candidates = torch.rand(40, 4)

        residuals = evaluate_candidate_residuals(
            self.model,
            candidates,
            batch_size=10,
        )

        self.assertEqual(residuals.shape, (40,))
        self.assertTrue(torch.isfinite(residuals).all())

    def test_adaptive_sampling_adds_points(self):
        updated, stats = adaptive_resample_collocation_points(
            self.model,
            self.existing,
            n_new_points=20,
            n_candidates=100,
            seed=42,
        )

        self.assertGreaterEqual(len(updated), len(self.existing))
        self.assertEqual(stats["candidate_count"], 100)
        self.assertEqual(stats["requested_new_points"], 20)

    def test_sampling_is_reproducible(self):
        first, _ = adaptive_resample_collocation_points(
            self.model, self.existing,
            n_new_points=20, n_candidates=100, seed=42,
        )

        second, _ = adaptive_resample_collocation_points(
            self.model, self.existing,
            n_new_points=20, n_candidates=100, seed=42,
        )

        self.assertTrue(torch.equal(first, second))

    def test_points_remain_in_domain(self):
        updated, _ = adaptive_resample_collocation_points(
            self.model,
            self.existing,
            n_new_points=20,
            n_candidates=100,
        )

        self.assertTrue(torch.all(updated >= 0))
        self.assertTrue(torch.all(updated <= 1))

    def test_invalid_candidate_count(self):
        with self.assertRaises(ValueError):
            adaptive_resample_collocation_points(
                self.model,
                self.existing,
                n_new_points=100,
                n_candidates=50,
            )

    def test_model_training_state_is_restored(self):
        self.model.train()

        evaluate_candidate_residuals(
            self.model,
            torch.rand(10, 4),
        )

        self.assertTrue(self.model.training)


if __name__ == "__main__":
    unittest.main()
