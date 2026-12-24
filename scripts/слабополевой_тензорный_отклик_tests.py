"""Проверки ограничений на единый тензор Θ."""
import unittest

import sympy as sp

from слабополевой_тензорный_отклик import (
    exact_isotropic_constraint,
    rotational_tensor_form,
    transverse_tensor_wave,
    weak_isotropic_response,
)


class WeakTensorResponseTests(unittest.TestCase):
    def test_weak_spatial_response_has_opposite_sign(self):
        result = weak_isotropic_response()
        self.assertEqual(result['x'], -result['u'])

    def test_weak_refraction_has_double_potential(self):
        result = weak_isotropic_response()
        self.assertEqual(result['refractive_log'], 2*result['potential'])

    def test_weak_deflection_has_observed_coefficient(self):
        result = weak_isotropic_response()
        expected = (4*result['gravitation']*result['mass']
                    /(result['impact']*result['c']**2))
        self.assertEqual(result['deflection'], expected)

    def test_reduced_normalization_is_not_split_between_two_fields(self):
        result = weak_isotropic_response()
        expected = result['c']**2/(4*sp.pi*result['gravitation'])
        self.assertEqual(result['normalization'], expected)

    def test_exact_constraint_contains_weak_relation(self):
        result = exact_isotropic_constraint()
        self.assertEqual(result['vacuum_slope'], -1)

    def test_exact_constraint_has_fixed_second_order(self):
        result = exact_isotropic_constraint()
        self.assertEqual(result['vacuum_curvature'], sp.Rational(1, 2))

    def test_exact_constraint_is_not_linear_valley(self):
        result = exact_isotropic_constraint()
        difference = sp.simplify(result['x']+result['u'])
        self.assertNotEqual(difference, 0)

    def test_field_space_form_is_rotation_invariant(self):
        result = rotational_tensor_form()
        self.assertEqual(result['difference'], 0)

    def test_transverse_traceless_wave_has_two_components(self):
        result = transverse_tensor_wave()
        expected = sp.Matrix([
            [result['plus'], result['cross'], 0],
            [result['cross'], -result['plus'], 0],
            [0, 0, 0],
        ])
        self.assertEqual(result['reduced'], expected)

    def test_reduced_wave_is_transverse_and_traceless(self):
        result = transverse_tensor_wave()
        self.assertEqual(
            result['reduced']*result['wave_direction'], sp.zeros(3, 1))
        self.assertEqual(sp.trace(result['reduced']), 0)


if __name__ == '__main__':
    unittest.main()
