"""Проверки минимальной скалярной статической ветви."""

import unittest

import sympy as sp

from скалярная_статическая_ветвь import (
    compression_time_bound,
    exterior_energy,
    exterior_solution,
    light_deflection,
    packet_lagrangian_expansion,
    weak_observable_coefficients,
)


class ScalarStaticBranchTests(unittest.TestCase):
    def test_exterior_field_is_harmonic(self):
        self.assertEqual(exterior_solution()["laplacian"], 0)

    def test_finite_mass_has_positive_rate_at_positive_radius(self):
        result = exterior_solution()
        self.assertTrue(result["rate"].is_positive)
        self.assertEqual(result["center_limit"], 0)
        self.assertEqual(result["mass_limit"], 0)

    def test_exterior_energy_diverges_only_at_zero_radius(self):
        result = exterior_energy()
        expected = (
            result["gravitational"] * result["mass"]**2
            / (2 * result["surface"])
        )
        self.assertEqual(sp.simplify(result["energy"] - expected), 0)
        self.assertEqual(result["collapse_limit"], sp.oo)

    def test_first_post_newtonian_coefficients_match(self):
        result = weak_observable_coefficients()
        self.assertEqual(result["beta"], 1)
        self.assertEqual(result["gamma"], 1)

    def test_remote_process_never_reaches_zero_radius(self):
        result = compression_time_bound()
        self.assertEqual(result["limit"], sp.oo)

    def test_massive_packet_has_required_first_post_newtonian_terms(self):
        result = packet_lagrangian_expansion()
        self.assertEqual(
            sp.simplify(result["post_newtonian"] - result["expected"]), 0
        )

    def test_light_deflection_has_observed_leading_coefficient(self):
        result = light_deflection()
        self.assertEqual(
            result["angle"], 4 * result["strength"] / result["impact"]
        )


if __name__ == "__main__":
    unittest.main()
