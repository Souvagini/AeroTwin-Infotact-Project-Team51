
import unittest

from scientific_ml.pinn.collocation import generate_collocation_points


class TestCollocationPoints(unittest.TestCase):

    def test_generated_point_count(self):
        points = generate_collocation_points(n_points=100)

        self.assertEqual(len(points), 100)

    def test_coordinate_columns(self):
        points = generate_collocation_points(n_points=100)

        self.assertEqual(
            list(points.columns),
            ["x", "y", "z", "t"],
        )

    def test_coordinates_within_domain(self):
        points = generate_collocation_points(n_points=100)

        self.assertTrue((points >= 0.0).all().all())
        self.assertTrue((points <= 1.0).all().all())

    def test_no_missing_values(self):
        points = generate_collocation_points(n_points=100)

        self.assertFalse(points.isnull().values.any())

    def test_invalid_point_count(self):
        with self.assertRaises(ValueError):
            generate_collocation_points(n_points=0)


if __name__ == "__main__":
    unittest.main()
