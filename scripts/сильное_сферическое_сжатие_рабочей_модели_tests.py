"""Проверки сильного сферического сжатия рабочей Θ."""

import unittest

import sympy as sp

from сильное_сферическое_сжатие_рабочей_модели import (
    canonical_repackaging,
    exact_exterior_profile,
    exterior_reduced_functional,
    finite_mass_zero_rate_limit,
    massive_surface_speed,
    material_surface_action,
    integrate_material_surface,
    propagation_measure,
    radial_causal_bound,
    remote_process_duration,
)


class StrongSphericalCompressionTests(unittest.TestCase):
    def test_canonical_repackaging_is_invertible(self):
        result = canonical_repackaging()
        self.assertEqual(result["recovered_shift"], result["shift"])
        self.assertEqual(result["recovered_d"], result["d"])
        self.assertEqual(
            sp.simplify(result["determinant"] - result["expected_determinant"]),
            0,
        )
        self.assertEqual(
            sp.simplify(
                result["propagation_determinant"]
                - result["expected_propagation_determinant"]
            ),
            0,
        )

    def test_propagation_measure_differs_from_ordinary_spatial_measure(self):
        result = propagation_measure()
        expected = 1 / sp.sqrt(result["determinant_f"])
        self.assertEqual(sp.simplify(result["measure_ratio"] - expected), 0)

    def test_exact_reduced_integrand_is_regular_at_boundary(self):
        result = exact_exterior_profile()
        expected = 4 * result["scale"]**2 / result["radius"]**4
        self.assertEqual(sp.simplify(result["reduced_density"] - expected), 0)
        boundary = sp.limit(
            result["reduced_density"], result["radius"], result["scale"], dir="+"
        )
        self.assertEqual(boundary, 4 / result["scale"]**2)

    def test_exterior_reduced_functional_has_newtonian_radial_form(self):
        result = exterior_reduced_functional()
        expected = (
            result["gravitation"] * result["mass"]**2
            / (2 * result["surface"])
        )
        self.assertEqual(
            sp.simplify(result["normalized_functional"] - expected), 0
        )

    def test_reduced_functional_is_finite_at_zero_rate_boundary(self):
        result = exterior_reduced_functional()
        self.assertEqual(
            result["boundary_value"], result["mass"] * result["c"]**2
        )

    def test_surface_rate_tends_to_zero_at_fixed_mass_parameter(self):
        result = finite_mass_zero_rate_limit()
        self.assertEqual(result["zero_rate_limit"], 0)
        self.assertEqual(
            result["leading_ratio"], 1 / (2 * result["scale"])
        )

    def test_radial_causal_speed_vanishes_linearly(self):
        result = radial_causal_bound()
        expected = result["c"] / (8 * result["scale"])
        self.assertEqual(result["boundary_slope"], expected)

    def test_massive_packet_respects_causal_bound(self):
        result = massive_surface_speed()
        expected = sp.sqrt(
            1 - result["rate"]**2 / result["specific_energy"]**2
        )
        self.assertEqual(sp.simplify(result["causal_ratio"] - expected), 0)

    def test_massive_and_massless_boundary_slopes_agree(self):
        result = massive_surface_speed()
        self.assertEqual(
            result["massive_boundary_slope"], result["boundary_slope"]
        )

    def test_remote_process_duration_to_boundary_diverges(self):
        result = remote_process_duration()
        self.assertEqual(result["limit"], sp.oo)

    def test_surface_action_reproduces_clock_energy_and_speed(self):
        result = material_surface_action()
        expected_energy = (
            result["mass"]*result["c"]**2*result["rate"]
            / result["kinetic_root"]
        )
        self.assertEqual(sp.simplify(result["energy"]-expected_energy), 0)
        expected_clock = result["rate"]**2/result["specific_energy"]
        self.assertEqual(
            sp.simplify(result["surface_clock_rate"]-expected_clock), 0,
        )

    def test_sharp_surface_approaches_but_does_not_reach_boundary(self):
        result = integrate_material_surface(end=60)
        self.assertTrue(all(result["gaps"] > 0))
        self.assertLess(result["gaps"][-1], result["gaps"][0])
        self.assertAlmostEqual(
            result["decay_time"], result["predicted_decay_time"], delta=0.15,
        )

    def test_surface_and_its_clock_both_slow_monotonically(self):
        result = integrate_material_surface(end=30)
        self.assertTrue(all(spd < 0 for spd in result["speeds"][:-1]))
        self.assertTrue(all(
            later < earlier for earlier, later in zip(
                result["rates"], result["rates"][1:],
            )
        ))
        self.assertTrue(all(
            later < earlier for earlier, later in zip(
                result["surface_clock_rates"],
                result["surface_clock_rates"][1:],
            )
        ))


if __name__ == "__main__":
    unittest.main()
