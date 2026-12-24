"""Проверки переноса стационарной звезды в динамические переменные."""

import unittest

from стационарная_звезда_в_совместной_динамике import (
    stationary_dynamic_state,
    stationarity_residual,
)


class StationaryDynamicStarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.state, cls.data = stationary_dynamic_state(
            central_amplitude=0.08,
            cells=160,
            outer=24,
            outer_isotropic=35,
        )

    def test_constraints_survive_radial_change(self):
        self.assertLess(self.data["scale_error"], 0.03)
        self.assertLess(self.data["rate_error"], 0.03)

    def test_state_is_phase_rotation_to_grid_accuracy(self):
        residual = stationarity_residual(
            self.model, self.state, self.data["omega"],
        )
        self.assertLess(residual, 0.01)

    def test_stationary_state_has_ordered_charge_layers(self):
        result = self.model.observe(self.state)
        radii = [
            result["charge_quantiles"][fraction]["radius"]
            for fraction in (0.5, 0.9, 0.99)
        ]
        self.assertEqual(radii, sorted(radii))
        self.assertGreater(result["minimum_rate"], 0)


if __name__ == "__main__":
    unittest.main()
