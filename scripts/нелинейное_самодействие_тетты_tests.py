"""Проверки нелинейного самодействия Θ."""
import unittest

import sympy as sp

from нелинейное_самодействие_тетты import (
    canonical_component_map,
    external_time_asymptote,
    first_order_closure,
    isotropic_vacuum_solution,
    normalization_match,
    nonlinear_degree_count,
    reduced_static_coefficient,
)


class NonlinearSelfInteractionTests(unittest.TestCase):
    def test_one_cubic_term_closes_first_order_action(self):
        result = first_order_closure()
        self.assertEqual(result['closure_residual'], 0)

    def test_spatial_vacuum_equation_is_harmonic(self):
        result = isotropic_vacuum_solution()
        self.assertEqual(result['spatial_laplace'], 0)

    def test_rate_solves_second_vacuum_equation(self):
        result = isotropic_vacuum_solution()
        self.assertEqual(result['rate_flux'], 0)

    def test_remaining_radial_equation_ties_both_constants(self):
        result = isotropic_vacuum_solution()
        self.assertEqual(
            result['required_rate_constant'], 2*result['scale'])
        fixed_residual = result['radial_residual'].subs(
            result['rate_constant'], result['required_rate_constant'])
        self.assertEqual(sp.simplify(fixed_residual), 0)

    def test_spatial_response_is_derived_from_harmonic_solution(self):
        result = isotropic_vacuum_solution()
        expected = (1+result['scale']/result['radius'])**-4
        self.assertEqual(sp.simplify(result['d']-expected), 0)

    def test_clock_rate_is_derived_from_flux_equation(self):
        result = isotropic_vacuum_solution()
        expected = ((result['radius']-result['scale'])
                    /(result['radius']+result['scale']))
        self.assertEqual(sp.simplify(result['rate']-expected), 0)

    def test_mass_normalization_recovers_static_reference(self):
        result = isotropic_vacuum_solution()
        mu = sp.symbols('mu', positive=True)
        substitution = {result['scale']: mu/2}
        expected_rate = ((1-mu/(2*result['radius']))
                         /(1+mu/(2*result['radius'])))
        expected_d = (1+mu/(2*result['radius']))**-4
        self.assertEqual(sp.simplify(
            result['rate'].subs(substitution)-expected_rate), 0)
        self.assertEqual(sp.simplify(
            result['d'].subs(substitution)-expected_d), 0)

    def test_nonlinear_action_reduces_to_required_coefficient(self):
        result = reduced_static_coefficient()
        self.assertEqual(result['ratio'], -2)

    def test_tensor_normalization_equals_scalar_normalization(self):
        result = normalization_match()
        self.assertEqual(
            result['reduced_gradient_prefactor'], result['expected'])

    def test_spatial_propagation_block_stays_positive(self):
        result = canonical_component_map()
        self.assertEqual(sp.simplify(
            result['determinant']-result['expected_determinant']), 0)
        self.assertTrue(result['expected_determinant'].is_positive)

    def test_nonlinear_constraint_count_leaves_two_waves(self):
        result = nonlinear_degree_count()
        self.assertEqual(result['spatial_hessian_rank'], 6)
        self.assertEqual(result['full_hessian_rank'], 6)
        self.assertEqual(result['primary_nullity'], 4)
        self.assertEqual(result['physical_phase_variables'], 4)
        self.assertEqual(result['physical_configuration_variables'], 2)

    def test_signal_speed_vanishes_linearly_at_boundary(self):
        result = external_time_asymptote()
        expected = result['c']/(8*result['scale'])
        self.assertEqual(result['boundary_slope'], expected)

    def test_external_travel_time_diverges(self):
        result = external_time_asymptote()
        self.assertEqual(result['divergent_limit'], sp.oo)


if __name__ == '__main__':
    unittest.main()
