"""Проверки вариаций и границ применимости сокращения действия."""
import unittest
import sympy as sp
from background.соответствие_действия import (
    isotropic_density, independent_static_variables, restriction_to_static_branch,
    source_constraint, positive_lapse_check, isotropic_vacuum_solution,
    spherical_hamiltonian_constraint, infinite_state_distance_condition,
)


class CorrespondenceTests(unittest.TestCase):
    def test_matter_clock_and_front_follow_from_same_density(self):
        e = isotropic_density()
        ct = sp.diff(e['matter'], e['kinetic'])
        cx = -sp.diff(e['matter'], e['gradient'])
        cm = -sp.diff(e['matter'], e['amplitude'])/e['mu']**2
        self.assertEqual(sp.simplify(cm/ct), e['s']**2)
        self.assertEqual(sp.simplify(cx/ct), e['s']**2/e['B']**2)

    def test_independent_static_variations_give_two_harmonic_equations(self):
        e = independent_static_variables()
        R = e['radius']
        self.assertEqual(sp.simplify(e['mapped']-e['df']*e['dA']/(2*sp.pi*e['G'])), 0)
        for equation, opposite in zip(e['equations'], reversed(e['fields'])):
            expected = -sp.diff(R**2*sp.diff(opposite, R), R)/(2*sp.pi*e['G'])
            self.assertEqual(sp.simplify(equation-expected), 0)

    def test_full_radial_equation_fixes_remaining_exterior_constant(self):
        e = isotropic_vacuum_solution()
        self.assertEqual(e['required_rate_constant'], 2*e['scale'])
        residual = e['radial_residual'].subs(e['rate_constant'], e['required_rate_constant'])
        self.assertEqual(sp.simplify(residual), 0)

    def test_static_restriction_matches_old_gradient_but_not_time(self):
        e = restriction_to_static_branch()
        self.assertEqual(sp.simplify(e['static']+e['dq']**2/(2*sp.pi*e['G'])), 0)
        self.assertEqual(e['kinetic_ratio'].subs(e['q'], 0), -3)
        self.assertEqual(sp.simplify(e['kinetic_ratio']+3*(1-e['q'])/(1+e['q'])), 0)

    def test_lapse_source_does_not_vanish_with_nonzero_matter(self):
        e = source_constraint()
        rho = e['kinetic']+e['gradient']+e['mu']**2*e['amplitude']
        self.assertEqual(sp.simplify(e['source']+rho), 0)

    def test_positive_reparametrization_preserves_lapse_equation(self):
        u, N = sp.symbols('u N', real=True)
        L = sp.Function('L')(N)
        actual = sp.diff(L.subs(N, sp.exp(-u)), u)
        expected = (-N*sp.diff(L, N)).subs(N, sp.exp(-u))
        self.assertEqual(sp.simplify(actual-expected), 0)

    def test_horizon_does_not_require_vanishing_lapse_or_determinant(self):
        e = positive_lapse_check()
        self.assertEqual(e['determinant'], -1)
        self.assertEqual(e['null_residual'], 0)
        self.assertEqual(e['outward_speed'].subs(e['radius'], 2*e['mass']), 0)
        self.assertEqual(e['fixed_clock_rate_squared'].subs(e['radius'], 2*e['mass']), 0)

    def test_spherical_hamiltonian_constraint_accepts_exterior_profile(self):
        result = spherical_hamiltonian_constraint()
        self.assertEqual(result['residual'], 0)

    def test_common_characteristic_places_zero_rate_at_infinite_distance(self):
        result = infinite_state_distance_condition()
        expected = 64*result['c']**2/(sp.pi*result['G'])
        self.assertEqual(sp.simplify(result['leading']-expected), 0)
        integrand = sp.sqrt(result['temporal'])
        epsilon = sp.symbols('epsilon', positive=True)
        distance = sp.integrate(integrand, (result['s'], epsilon, 1))
        self.assertEqual(sp.limit(distance, epsilon, 0, dir='+'), sp.oo)


if __name__ == '__main__':
    unittest.main()
