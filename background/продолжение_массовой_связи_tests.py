"""Проверки вариаций, массового баланса и причинной подстановки."""

import unittest

import sympy as sp

from background.продолжение_массовой_связи import (
    augmentation_balance,
    delayed_quadratic_variation,
    local_variation,
    mass_balance,
    two_component_weak_source,
    two_component_linear_variation,
    exact_two_component_mass,
    scalar_full_variation,
    wave_hamiltonian,
)


class MassContinuationTests(unittest.TestCase):
    def test_euler_variation_with_field_dependent_source(self):
        self.assertEqual(local_variation(), 0)

    def test_mass_defect_is_source_derivative(self):
        result = mass_balance()
        derivative = sp.Symbol("D", real=True, nonzero=True)
        self.assertEqual(result, derivative)
        self.assertEqual(result.subs(derivative, 0), 0)

    def test_same_hamiltonian_controls_rest_and_propagation(self):
        result = wave_hamiltonian()
        symbols = {str(x): x for x in result["rest_frequency_squared"].free_symbols}
        u, mu = symbols["u"], symbols["mu"]
        self.assertEqual(
            sp.simplify(result["rest_frequency_squared"]-mu**2*sp.exp(-2*u)), 0
        )
        c = next(x for x in result["speed_squared"].free_symbols if str(x) == "c")
        self.assertEqual(
            sp.simplify(result["central_speed_squared"]-c**2*sp.exp(-4*u)), 0
        )

    def test_spatial_response_changes_mass_for_nonzero_wave_gradient(self):
        density = wave_hamiltonian()["central_mass_defect_density"]
        substitutions = {x: 1 for x in density.free_symbols}
        self.assertLess(float(density.subs(substitutions)), 0)
        gradient = next(x for x in density.free_symbols if str(x) == "g")
        self.assertEqual(density.subs(gradient, 0), 0)

    def test_homogeneous_augmentation_preserves_integrated_identity(self):
        result = augmentation_balance()
        self.assertEqual(result["homogeneous_defect"], 0)
        self.assertEqual(
            sp.simplify(result["tied_defect"]+result["tied_y_variation"]), 0
        )

    def test_retarded_substitution_is_not_retarded_variation(self):
        result = delayed_quadratic_variation()
        self.assertEqual(result["gradient"], result["symmetric_gradient"])
        self.assertNotEqual(result["gradient"], result["retarded_gradient"])
        # Самый ранний момент получает вклад от будущих источников.
        self.assertNotEqual(result["hessian"][0, 2], 0)

    def test_two_component_cold_limit_and_gradient_mass(self):
        result = two_component_weak_source()
        b = sp.Symbol("b", real=True, nonzero=True)
        d = sp.Symbol("d", real=True, nonzero=True)
        self.assertEqual(sp.simplify(result["cold_ratio"]-b/(2*d)), 0)
        self.assertEqual(result["cold_ratio"].subs(b, 2*d), 1)
        p = sp.Symbol("P", real=True, nonzero=True)
        self.assertEqual(result["mass_excess_energy"], p)

    def test_two_component_positive_gradient_matrix(self):
        result = two_component_weak_source()
        b = sp.Symbol("b", real=True, nonzero=True)
        d = sp.Symbol("d", real=True, nonzero=True)
        matrix = result["gradient_matrix"].subs({b: sp.Rational(1, 4), d: sp.Rational(1, 8)})
        self.assertGreater(matrix.det(), 0)
        self.assertGreater(matrix[0, 0], 0)

    def test_two_component_equations_follow_from_variation(self):
        self.assertEqual(two_component_linear_variation(), [0, 0])

    def test_exact_mass_gap_includes_boundary_terms(self):
        self.assertEqual(
            exact_two_component_mass(),
            sp.Symbol("P", real=True, nonzero=True),
        )

    def test_scalar_equations_follow_from_same_functional(self):
        self.assertTrue(all(value == 0 for value in scalar_full_variation().values()))


if __name__ == "__main__":
    unittest.main()
