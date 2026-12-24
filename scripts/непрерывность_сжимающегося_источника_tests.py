"""Проверки непрерывности заряда и траектории; отдельно от вычислительного модуля."""
import math
import unittest

import sympy as sp
from scipy.integrate import solve_ivp

from непрерывность_сжимающегося_источника import (
    continuity_expressions, phase_compatibility, core_escape, remaining_equations,
)


class ContinuityTests(unittest.TestCase):
    def test_total_conservation_does_not_imply_local_conservation(self):
        r=continuity_expressions()
        self.assertEqual(r['integrated_rate'],0)
        self.assertEqual(r['dilation'].subs(r['y'],0),3)
        self.assertGreater(float(r['squared_relative']),0.)

    def test_material_flux_cancels_density_rate(self):
        r=continuity_expressions(); y=r['y']
        divergence=sp.diff(y**3*r['density'],y)/y**2
        self.assertEqual(sp.simplify(divergence-r['dilation']),0)

    def test_phase_integrability_selects_size_law(self):
        r=phase_compatibility(); size=r['size']; rate=r['rate']; acc=r['acceleration']
        expression=r['time_derivative'].subs({r['amplitude_power']:1,r['slowing_power']:2})
        self.assertEqual(sp.simplify(expression-acc/size**4+4*rate**2/size**5),0)
        k=sp.symbols('k',positive=True)
        self.assertEqual(sp.simplify(expression.subs({rate:-k*size**4,acc:4*k*k*size**7})),0)

    def test_ray_crossing_against_ode(self):
        for emitted in (1.,.5,.25):
            expected=core_escape(emitted)
            def rhs(t,state):
                size,radius=state
                return [-size**4,size**2]
            def edge(t,state): return state[1]-state[0]
            edge.terminal=True
            result=solve_ivp(rhs,(0,2*expected['duration']),[emitted,0.],events=edge,
                             rtol=1e-11,atol=1e-12,max_step=.02)
            self.assertTrue(result.success)
            self.assertEqual(len(result.t_events[0]),1)
            self.assertAlmostEqual(result.t_events[0][0],expected['duration'],places=7)

    def test_late_emission_is_finite_but_delayed(self):
        durations=[core_escape(e)['duration'] for e in (1.,.5,.25,.125)]
        self.assertTrue(all(math.isfinite(v) for v in durations))
        self.assertEqual(durations,sorted(durations))
        result=core_escape(1e-5)
        self.assertAlmostEqual(result['duration']/result['frozen_crossing_time'],1.,places=8)

    def test_invalid_input(self):
        for bad in (0.,-1.,math.nan,math.inf):
            with self.assertRaises(ValueError): core_escape(bad)

    def test_amplitude_equation_has_nonzero_mass_coefficient(self):
        r=remaining_equations(); size=r['size']; y=r['y']; f=r['f']
        coefficient=sp.expand(r['amplitude_residual']).coeff(size,3)
        self.assertEqual(sp.simplify(coefficient-r['mass']**2*f),0)
        laplacian=sp.diff(f,y,2)+2*sp.diff(f,y)/y
        expected=(size*(-r['omega']**2*f-r['c']**2*laplacian+r['coupling']*f**3)
                  +size**3*r['mass']**2*f
                  +r['kappa']**2*size**5*(y*sp.diff(r['dilation'],y)
                                        +r['omega']**2*y*y*f/r['c']**2))
        self.assertEqual(sp.simplify(r['amplitude_residual']-expected),0)

    def test_zero_radial_tensor_is_not_sourced_consistently(self):
        r=remaining_equations()
        # Внутри профиля градиент R ненулевой, источник X строго отрицателен.
        self.assertTrue(r['radial_x_source'].subs(r['y'],sp.Rational(1,2)).is_negative)

    def test_zero_mixed_component_fails_for_all_frequencies(self):
        r=remaining_equations(); y=r['y']
        polynomial=sp.cancel(r['radial_w_source']/(-r['c']*r['kappa']*y*(1-y*y)**4))
        self.assertEqual(sp.expand(polynomial).coeff(y,4),r['omega']**2/r['c']**2)
        self.assertNotEqual(sp.expand(polynomial).subs(r['omega'],0),0)

    def test_uniform_u_cannot_match_nonuniform_positive_source(self):
        r=remaining_equations(); y=r['y']
        self.assertEqual(sp.diff(r['u_left'],y),0)
        self.assertEqual(r['density'].subs(y,1),0)
        self.assertTrue(r['density'].subs(y,0).is_positive)


if __name__=='__main__':
    unittest.main()
