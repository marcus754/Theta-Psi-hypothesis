"""Проверки статической границы лагранжиана Θ–Ψ."""
import unittest

import sympy as sp

from слабополевое_сравнение_ото import (
    direct_static_effects,
    exact_static_reduction,
    nonperturbative_boundary_potential,
    post_newtonian_packet_expansion,
    required_static_kinetic,
    static_observable_ratios,
)


class WeakFieldComparisonTests(unittest.TestCase):
    def test_clock_and_spatial_factors_have_one_common_parameter(self):
        result = exact_static_reduction()
        self.assertEqual(sp.simplify(sp.exp(-result['u'])-result['s']), 0)
        self.assertEqual(sp.simplify(sp.exp(2*result['x'])-result['d']), 0)

    def test_reduction_is_not_the_old_linear_valley(self):
        result = exact_static_reduction()
        u = result['field_u']
        expansion = sp.series(result['x_of_u'], u, 0, 4)
        expected = -u+u**2/4+sp.O(u**4)
        self.assertEqual(expansion, expected)

    def test_exact_refractive_index(self):
        result = exact_static_reduction()
        expected = (1+result['q'])**3/(1-result['q'])
        self.assertEqual(sp.simplify(result['refractive_index']-expected), 0)

    def test_target_profile_requires_tanh_nonlinearity(self):
        result = required_static_kinetic()
        self.assertEqual(result['ratio'], sp.tanh(result['u']/2))
        self.assertEqual(result['equation_ratio'], result['ratio'])

    def test_required_kinetic_solves_exact_vacuum_profile(self):
        result = required_static_kinetic()
        self.assertEqual(result['residual'], 0)

    def test_packet_action_has_required_first_post_newtonian_terms(self):
        result = post_newtonian_packet_expansion()
        self.assertEqual(sp.simplify(result['dynamical']-result['expected']), 0)

    def test_static_observable_coefficients_match(self):
        self.assertEqual(static_observable_ratios(), {
            'beta': 1, 'gamma': 1, 'light_deflection': 1,
            'signal_delay': 1, 'perihelion': 1,
            'nordtvedt_static': 0,
        })

    def test_light_deflection_follows_from_refraction(self):
        result = direct_static_effects()
        self.assertEqual(result['deflection'], 4*result['mu']/result['impact'])

    def test_probe_acceleration_does_not_depend_on_probe_mass(self):
        result = direct_static_effects()
        self.assertEqual(sp.diff(result['acceleration'], result['mass']), 0)

    def test_boundary_potential_is_flat_at_weak_field_vacuum(self):
        result = nonperturbative_boundary_potential()
        self.assertEqual(result['weak_limits'], (0, 0, 0, 0, 0, 0, 0))

    def test_boundary_potential_keeps_inverse_s_strong_limit(self):
        result = nonperturbative_boundary_potential()
        self.assertEqual(result['strong_limit'], result['scale'])


if __name__ == '__main__':
    unittest.main()
