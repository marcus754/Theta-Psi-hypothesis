"""Проверки приведённого уравнения Θ."""
import unittest

import sympy as sp

from скалярное_уравнение_рабочей_модели import (
    boundary_potential,
    exact_static_solution,
    reduced_coefficients,
    reduced_scalar_equation,
    weak_static_limit,
)


class ScalarEquationTests(unittest.TestCase):
    def test_spatial_factor_is_positive(self):
        result = reduced_coefficients()
        self.assertTrue(result['spatial'].is_positive)

    def test_clock_and_space_are_not_independent_modes(self):
        result = reduced_coefficients()
        expected = 2*sp.log((1+result['s'])/2)
        self.assertEqual(result['x'], expected)

    def test_rest_energy_sources_positive_slowing_field(self):
        result = weak_static_limit()
        expected = result['gravitational']*result['mass']/result['c']**2
        self.assertEqual(result['coefficient'], expected)
        self.assertTrue(result['outside_solution'].is_positive)

    def test_normalization_of_reduced_action(self):
        result = weak_static_limit()
        expected = result['c']**2/(4*sp.pi*result['gravitational'])
        self.assertEqual(result['a'], expected)

    def test_exact_static_branch_solves_vacuum_equation(self):
        result = exact_static_solution()
        self.assertEqual(result['residual'], 0)

    def test_reduced_equation_has_no_relative_mode_parameters(self):
        result = reduced_scalar_equation()
        names = {symbol.name for symbol in result['equation'].free_symbols}
        self.assertFalse({'K_0', 'ell_y', 'kappa_y'} & names)

    def test_static_reduction_does_not_assume_scalar_time_kinetic(self):
        result = reduced_scalar_equation()
        names = {symbol.name for symbol in result['equation'].free_symbols}
        self.assertFalse({'u_t', 'u_tt'} & names)

    def test_resting_matter_source_has_expected_sign(self):
        result = reduced_scalar_equation()
        coefficient = sp.diff(
            result['matter_source'], result['matter_potential'])
        self.assertEqual(coefficient, result['s'])

    def test_reduced_equation_follows_from_action(self):
        result = reduced_scalar_equation()
        time, position = sp.symbols('t z', real=True)
        field = sp.Function('u')(position)
        matter = sp.Function('psi')(time, position)
        potential = sp.Function('V')(field)
        replace_u = {result['u']: field}
        s = result['s'].subs(replace_u)
        d = result['d'].subs(replace_u)
        spatial = result['spatial'].subs(replace_u)
        lagrangian = (
            -result['a']*result['c']**2*spatial
            *sp.diff(field, position)**2/2
            -potential+sp.diff(matter, time)**2/(2*s)
            -s*result['c']**2*d*sp.diff(matter, position)**2/2
            -s*result['matter_potential']
        )
        euler = (
            sp.diff(sp.diff(lagrangian, sp.diff(field, position)), position)
            -sp.diff(lagrangian, field)
        )
        substitutions = {
            result['u']: field,
            result['grad_u_sq']: sp.diff(field, position)**2,
            result['laplace_u']: sp.diff(field, position, 2),
            result['psi_t_sq']: sp.diff(matter, time)**2,
            result['grad_psi_sq']: sp.diff(matter, position)**2,
            result['potential_prime']: sp.diff(potential, field),
        }
        expected = result['equation'].subs(substitutions)
        self.assertEqual(sp.simplify(euler-expected), 0)

    def test_boundary_potential_is_positive(self):
        result = boundary_potential()
        positive_form = (4*result['scale']*sp.sinh(result['u']/2)**2
                         *sp.exp(-result['threshold']**2/result['u']**2))
        self.assertEqual(
            sp.simplify(result['potential']-positive_form), 0)
        self.assertTrue(positive_form.is_positive)


if __name__ == '__main__':
    unittest.main()
