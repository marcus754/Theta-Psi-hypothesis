"""Проверки гидростатического эталона фазовой жидкости."""

import unittest

import numpy as np

from стационарная_фазовая_жидкость import (
    equation_of_state,
    find_extremum,
    sequence,
    solve_star,
)


class StaticPhaseFluidTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.star = solve_star(1.8, samples=300)

    def test_surface_is_physical_zero_of_matter(self):
        star = self.star
        self.assertAlmostEqual(star.chemical_potential[-1], 1.0, places=11)
        self.assertAlmostEqual(star.pressure[-1], 0.0, places=13)
        self.assertAlmostEqual(star.number_density[-1], 0.0, places=13)

    def test_phase_equilibrium_constant_is_conserved(self):
        invariant = self.star.lapse*self.star.chemical_potential
        relative_spread = np.ptp(invariant)/np.mean(invariant)
        self.assertLess(relative_spread, 2e-12)

    def test_solution_stays_outside_its_gravitational_radius(self):
        star = self.star
        self.assertGreater(star.compactness, 0.0)
        self.assertLess(star.compactness, 1.0)
        self.assertTrue(np.all(np.diff(star.geometric_mass) >= -1e-12))
        self.assertTrue(np.all(np.diff(star.chemical_potential) <= 1e-12))

    def test_equation_of_state_is_causal_on_physical_branch(self):
        h = np.linspace(1.0, 20.0, 100)
        _, pressure, energy, sound = equation_of_state(h)
        self.assertTrue(np.all(pressure >= 0.0))
        self.assertTrue(np.all(energy >= 0.0))
        self.assertTrue(np.all((sound >= 0.0) & (sound < 1.0)))

    def test_sequence_changes_mass_and_compactness(self):
        family = sequence([1.05, 1.3, 2.0], samples=120)
        self.assertEqual(family["mass"].shape, (3,))
        self.assertTrue(np.all(np.isfinite(family["compactness"])))
        self.assertGreater(np.ptp(family["mass"]), 1e-3)

    def test_extremum_reproduces_reported_compactness(self):
        central, star = find_extremum(
            "compactness", (2.5, 3.2), samples=100,
        )
        self.assertAlmostEqual(central, 2.8335, places=3)
        self.assertAlmostEqual(star.compactness, 0.4970783, places=6)


if __name__ == "__main__":
    unittest.main()
