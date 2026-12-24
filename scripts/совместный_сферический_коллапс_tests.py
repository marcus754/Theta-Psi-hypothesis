"""Проверки сферического коллапса со связями Θ."""

import unittest

import numpy as np

from совместный_сферический_коллапс import (
    ConstrainedCollapse,
    evolve_constrained,
)


class ConstrainedCollapseTests(unittest.TestCase):
    def test_vacuum_has_unit_rate_and_zero_compactness(self):
        model = ConstrainedCollapse(cells=80, outer=16)
        state = np.zeros(4*model.cells)
        result = model.observe(state)
        self.assertAlmostEqual(result["minimum_rate"], 1.0)
        self.assertAlmostEqual(result["maximum_compactness"], 0.0)
        self.assertAlmostEqual(result["mass"], 0.0)

    def test_initial_complex_layer_has_finite_positive_rate(self):
        model = ConstrainedCollapse(cells=96, outer=20)
        state = model.initial_state(
            amplitude=0.02, center=7, width=1.2,
        )
        result = model.observe(state)
        self.assertTrue(result["finite"])
        self.assertGreater(result["minimum_rate"], 0)
        self.assertGreater(result["mass"], 0)
        self.assertNotEqual(result["charge"], 0)
        radii = [
            result["charge_quantiles"][fraction]["radius"]
            for fraction in (0.5, 0.9, 0.99)
        ]
        self.assertEqual(radii, sorted(radii))
        for shell in result["charge_quantiles"].values():
            self.assertGreater(shell["rate"], 0)
            self.assertGreater(shell["limit_gap"], 0)
        mass_radii = [
            result["mass_quantiles"][fraction]["radius"]
            for fraction in (0.5, 0.9, 0.99)
        ]
        self.assertEqual(mass_radii, sorted(mass_radii))
        self.assertLess(result["opposite_charge_fraction"], 1e-10)
        self.assertLess(result["momentum_constraint_residual"], 0.12)
        finer = ConstrainedCollapse(cells=192, outer=20)
        finer_state = finer.initial_state(
            amplitude=0.02, center=7, width=1.2,
        )
        finer_residual = finer.observe(
            finer_state,
        )["momentum_constraint_residual"]
        self.assertLess(finer_residual, result["momentum_constraint_residual"]/3)

    def test_weak_short_evolution_preserves_mass_and_charge(self):
        result = evolve_constrained(
            cells=96, outer=20, end=0.15, amplitude=0.01,
            field_mass=1.0, samples=3, rtol=2e-6,
        )
        initial, final = result["initial"], result["final"]
        self.assertLess(abs(final["mass"]/initial["mass"]-1), 2e-4)
        self.assertLess(abs(final["charge"]/initial["charge"]-1), 3e-3)
        self.assertLess(result["mass_error"], 2e-4)
        self.assertLess(result["charge_error"], 3e-3)

    def test_invalid_grid_and_layer_are_rejected(self):
        with self.assertRaises(ValueError):
            ConstrainedCollapse(cells=20)
        model = ConstrainedCollapse(cells=80, outer=16)
        with self.assertRaises(ValueError):
            model.initial_state(center=14, width=1)
        with self.assertRaises(ValueError):
            ConstrainedCollapse(field_mass=-1)


if __name__ == "__main__":
    unittest.main()
