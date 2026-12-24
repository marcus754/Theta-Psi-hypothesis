"""Отдельные проверки преддинамических ограничений центрального принципа."""

import unittest
import sympy as s
from . import центральный_отбор_динамики as calc


class CentralSelectionTests(unittest.TestCase):
    def zero(self,value):
        self.assertEqual(s.simplify(value),0)

    def test_product_rate_from_legendre_transform(self):
        x=calc.process_legendre()
        self.zero(-x['lagrangian']/x['mass']-x['a']*x['b'])
        self.zero(x['energy']-x['mass']*x['a']/x['b'])

    def test_mass_shell_and_group_velocity(self):
        x=calc.process_legendre()
        self.zero(x['energy']**2-x['c']**2*x['momentum']**2-x['mass']**2*x['a']**2)

    def test_phase_along_packet_is_product_not_frequency(self):
        x=calc.phase_identity()
        b=s.sqrt(1-x['velocity']**2/x['c']**2)
        self.zero(x['rate']-x['mu']*x['a']*b)
        self.zero(x['omega']*x['rate']-x['mu']**2*x['a']**2)

    def test_constant_rate_exchange_does_not_preserve_packet_energy(self):
        a,b,m=s.symbols('a b m',positive=True)
        self.assertNotEqual(s.factor(m*a/b-m*b/a),0)
        self.zero((a*b)-(b*a))

    def test_routh_charge_is_fixed_before_elimination(self):
        x=calc.phase_routh_reduction()
        expected=x['h']*x['dq']**2/2+x['linear']*x['dq']-x['Veff']
        self.zero(x['routh']-expected)
        self.zero(x['energy']-x['h']*x['dq']**2/2-x['Veff'])

    def test_stationary_energy_and_signal_cone_have_same_threshold(self):
        hessian,determinant=calc.stationary_energy_cone()
        ft,fx,beta=s.symbols('ft fx beta')
        self.zero(determinant-(fx/ft-beta*beta))
        self.assertTrue(hessian.subs({ft:1,fx:1,beta:0}).is_positive_definite)
        self.zero(determinant.subs({ft:1,fx:1,beta:1}))
        self.assertFalse(hessian.subs({ft:1,fx:1,beta:2}).is_positive_definite)

    def test_static_escape_limit_follows_from_energy_not_shift(self):
        b,escape=calc.escape_relation()
        a,c=s.symbols('a c',positive=True)
        self.zero(b-a)
        self.zero(escape**2-c*c*(1-a*a))

    def test_constant_finite_energy_allows_infinite_clock_approach(self):
        q,e,finite,infinite=calc.infinite_distance_examples()
        self.assertEqual(infinite,s.oo)
        self.assertTrue(finite.is_finite)
        self.zero(finite-1/s.sqrt(2*e))

    def test_point_exchange_is_singular_at_independent_rest_state(self):
        first,second=calc.exchange_regular_obstruction()
        self.assertEqual(first.rank(),1)
        self.assertEqual(second.rank(),0)

    def test_common_material_cone_condition(self):
        computed,expected=calc.field_matrix_constraints()
        self.zero(computed-expected)

    def test_additive_frequency_violates_same_process_product(self):
        delta,b=s.symbols('delta b',real=True)
        self.zero(calc.additive_phase_obstruction()-delta*(1-b))

    def test_common_cone_allows_regular_phase_reduction(self):
        phase,reduced,mixed=calc.regular_material_reduction()
        r,f,g,h=s.symbols('R f g h',nonzero=True)
        self.zero(phase-r*h/f)
        self.zero(reduced-f-r*r*g+r**4*h*h/f)
        self.zero(mixed)


if __name__=='__main__':
    unittest.main()
