"""Проверки ограниченной второй вариации стационарной звезды."""

import unittest

import numpy as np

from стационарная_звезда_скалярного_действия import solve_sequence
from устойчивость_стационарной_звезды import (
    fixed_charge_energy,
    scaling_curvature,
)


class StationaryStabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states = solve_sequence(
            [0.05, 0.10, 0.15, 0.18, 0.20], include_profiles=True,
        )

    def test_fixed_charge_functional_reproduces_energy(self):
        for state in self.states:
            self.assertAlmostEqual(
                fixed_charge_energy(state), state["energy"], places=10,
            )

    def test_stationary_gradient_is_small(self):
        result = scaling_curvature(self.states[-1])
        self.assertLess(np.max(np.abs(result["gradient"])), 1e-4)

    def test_restricted_curvature_changes_sign(self):
        weak = scaling_curvature(self.states[2])["eigenvalues"][0]
        beyond_turn = scaling_curvature(self.states[-1])["eigenvalues"][0]
        self.assertGreater(weak, 0)
        self.assertLess(beyond_turn, 0)

    def test_invalid_variation_is_rejected(self):
        with self.assertRaises(ValueError):
            fixed_charge_energy(self.states[0], (1, 0, 1))


if __name__ == "__main__":
    unittest.main()
