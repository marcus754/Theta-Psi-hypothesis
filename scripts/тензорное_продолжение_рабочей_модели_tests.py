"""Проверки линейного тензорного продолжения Θ."""
import unittest

import sympy as sp

from тензорное_продолжение_рабочей_модели import (
    conserved_source_coupling,
    combined_rate_redundancy,
    density_map_variation,
    constrained_isotropic_embedding,
    local_redundancy_conditions,
    naive_mode_count,
    positive_tensor_relabeling,
    propagation_tensor_map,
    propagation_map_jacobian,
    pure_redundancy_operator_check,
    static_source_relation,
    standalone_scalar_variation,
    transverse_wave_reduction,
)


class TensorCompletionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.propagation = propagation_tensor_map()

    def test_propagation_tensor_reproduces_matter_dispersion(self):
        result = self.propagation
        self.assertEqual(
            sp.simplify(result['dispersion']-result['expected_dispersion']), 0)

    def test_propagation_tensor_reproduces_process_rate(self):
        result = self.propagation
        self.assertEqual(
            sp.simplify(result['rate_from_propagation']
                        -result['expected_rate']), 0)

    def test_positive_theta_gives_one_negative_propagation_direction(self):
        result = self.propagation
        expected_schur = -(1+result['chi'])/result['s']**2
        self.assertEqual(sp.simplify(result['schur']-expected_schur), 0)
        self.assertTrue(expected_schur.is_negative)

    def test_theta_to_propagation_map_is_locally_invertible(self):
        result = propagation_map_jacobian()
        self.assertEqual(result['determinant'], 2/result['s']**6)
        self.assertTrue(result['determinant'].is_positive)

    def test_densitization_is_invertible_in_four_dimensions(self):
        result = density_map_variation()
        self.assertEqual(result['trace_eigenvalue'], -1)
        self.assertEqual(result['traceless_eigenvalue'], 1)

    def test_isotropic_trace_is_fixed_by_u(self):
        result = constrained_isotropic_embedding()
        self.assertEqual(result['x'], sp.log(result['d'])/2)

    def test_direct_positive_kinetic_has_nine_velocities(self):
        result = naive_mode_count()
        self.assertEqual(result['full_rank'], 9)

    def test_removing_vector_velocity_still_leaves_six(self):
        result = naive_mode_count()
        self.assertEqual(result['reduced_rank'], 6)

    def test_divergence_identity_fixes_three_coefficients(self):
        result = local_redundancy_conditions()
        expected = {
            result['b']: -result['a'],
            result['d']: -result['c'],
            result['e']: result['a'],
        }
        self.assertEqual(result['divergence_solution'], expected)

    def test_pure_redundancy_fixes_remaining_ratio(self):
        result = local_redundancy_conditions()
        residual = result['pure_redundancy_coefficients'].subs(
            result['complete_solution'])
        self.assertEqual(residual, sp.zeros(2, 1))

    def test_full_operator_annihilates_redundant_perturbation(self):
        result = pure_redundancy_operator_check()
        self.assertEqual(result['residual'], sp.zeros(4))

    def test_static_vacuum_equation_equalizes_amplitudes(self):
        result = static_source_relation()
        self.assertEqual(
            result['vacuum_solution'], result['time_amplitude'])

    def test_static_tensor_relation_is_x_minus_u(self):
        result = static_source_relation()
        self.assertEqual(result['theta_relation'], -result['u'])

    def test_wave_has_only_two_components(self):
        result = transverse_wave_reduction()
        self.assertEqual(result['component_count'], 2)

    def test_wave_is_transverse_and_traceless(self):
        result = transverse_wave_reduction()
        self.assertEqual(result['transverse'], sp.zeros(3, 1))
        self.assertEqual(result['trace'], 0)

    def test_conserved_matter_preserves_local_redundancy(self):
        result = conserved_source_coupling()
        self.assertEqual(result['conserved'], 0)

    def test_tensor_relabeling_keeps_quadratic_observable(self):
        result = positive_tensor_relabeling()
        self.assertEqual(result['invariant'], 0)

    def test_tensor_relabeling_keeps_positive_determinant(self):
        result = positive_tensor_relabeling()
        expected = result['theta_1']*result['theta_2']
        self.assertEqual(result['determinant'], expected)

    def test_field_motion_redistribution_keeps_process_rate(self):
        result = combined_rate_redundancy()
        self.assertEqual(result['transformed'], result['rate'])

    def test_standalone_scalar_potential_is_not_locally_redundant(self):
        result = standalone_scalar_variation()
        self.assertNotEqual(result['potential_change'], 0)

    def test_standalone_scalar_modulus_is_not_locally_redundant(self):
        result = standalone_scalar_variation()
        self.assertNotEqual(result['gradient_change'], 0)


if __name__ == '__main__':
    unittest.main()
