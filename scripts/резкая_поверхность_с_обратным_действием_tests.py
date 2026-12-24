"""Проверки резкой поверхности с динамическим однополевым q."""

import unittest

from резкая_поверхность_с_обратным_действием import (
    CoupledSurface,
    evolve_coupled_surface,
)


class CoupledSurfaceTests(unittest.TestCase):
    def test_initial_state_is_on_positive_branch(self):
        model = CoupledSurface(cells=64, outer=20)
        state, rest_mass, strength = model.initial_state()
        row = model.observe(state, rest_mass, strength)
        self.assertGreater(rest_mass, 0)
        self.assertGreater(row["q"], 0)
        self.assertLess(row["q"], 1)
        self.assertLess(row["speed"], 0)

    def test_short_coupled_evolution_conserves_energy(self):
        result = evolve_coupled_surface(
            cells=96, outer=24, end=0.5, samples=4, rtol=2e-8,
        )
        self.assertLess(result["energy_error"], 1e-7)
        self.assertLess(result["final"]["surface"], result["initial"]["surface"])

    def test_invalid_surface_data_are_rejected(self):
        model = CoupledSurface(cells=64, outer=20)
        with self.assertRaises(ValueError):
            model.initial_state(surface_q=1)


if __name__ == "__main__":
    unittest.main()
