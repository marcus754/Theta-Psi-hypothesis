"""Проверки связей, поляризаций и согласования источника линейной ветви."""
import unittest
import sympy as sp
from линейные_связи_тетты import operator_data, source_mapping, static_probe, matter_completion
from линейные_связи_тетты import clock_energy_comparison
from линейные_связи_тетты import homogeneous_kinetic


class LinearConstraintTests(unittest.TestCase):
    def test_identically_zero_divergence(self):
        e = operator_data()
        self.assertEqual((e['operator']*e['raised_k']).applyfunc(sp.expand), sp.zeros(4, 1))

    def test_four_gauge_directions(self):
        e = operator_data()
        gauge = sp.Matrix(e['gauge_values'])
        self.assertEqual((e['matrix']*gauge).applyfunc(sp.expand), sp.zeros(10, 1))
        on_wave = dict(zip(e['k'], [1, 0, 0, 1]))
        self.assertEqual(gauge.jacobian(e['xi']).subs(on_wave).rank(), 4)

    def test_two_physical_plane_wave_components(self):
        e = operator_data()
        on_wave = e['matrix'].subs(dict(zip(e['k'], [1, 0, 0, 1])))
        off_wave = e['matrix'].subs(dict(zip(e['k'], [2, 0, 0, 1])))
        self.assertEqual(off_wave.rank(), 6)
        self.assertEqual(on_wave.rank(), 4)
        self.assertEqual(10-on_wave.rank()-4, 2)

    def test_four_missing_accelerations(self):
        e = operator_data()
        kinetic = e['matrix'].subs(dict(zip(e['k'], [1, 0, 0, 0])))
        self.assertEqual(kinetic.rank(), 6)

    def test_temporal_components_have_no_homogeneous_kinetic_terms(self):
        e = homogeneous_kinetic()
        for component in e['entries'][:4]:
            self.assertEqual(sp.diff(e['kinetic'], component), 0)
        self.assertEqual(e['hessian'].rank(), 6)

    def test_spatial_kinetic_matches_trace_subtracted_form(self):
        e = homogeneous_kinetic()
        spatial = e['velocity'][1:4, 1:4]
        expected = sp.trace(spatial*spatial)-sp.trace(spatial)**2
        self.assertEqual(sp.expand(e['kinetic']-expected), 0)

    def test_trace_is_not_an_independent_positive_scalar_kinetic(self):
        e = homogeneous_kinetic()
        v = sp.symbols('v', real=True)
        values = {entry: 0 for entry in e['entries']}
        for i in range(1, 4):
            values[e['velocity'][i, i]] = v
        self.assertEqual(e['kinetic'].subs(values), -6*v**2)

    def test_required_source_correction(self):
        s = source_mapping()
        self.assertEqual(sp.expand(s['original']+s['correction']-s['required']), 0)

    def test_pure_gauge_has_zero_previous_probe_response(self):
        e = operator_data()
        values = sp.Matrix(e['gauge_values']).subs(dict(zip(e['k'], [-1, 0, 0, 1])))
        h = e['h'].subs(dict(zip(e['entries'], values)))
        n = sp.Matrix([0, 0, 1])
        u, w, x = h[0, 0]/2, h[0, 1:4].T, -h[1:4, 1:4]/2
        radar = -x+(n*w.T+w*n.T)/2+u*n*n.T
        self.assertEqual(radar.applyfunc(sp.expand), sp.zeros(3))

    def test_single_source_coupling_fixes_all_probe_coefficients(self):
        e = static_probe()
        self.assertEqual(e['time_coefficient'], 1+4*e['u'])
        self.assertEqual(e['spatial_coefficient'], 1)
        self.assertEqual(e['mass_coefficient'], 1+2*e['u'])

    def test_source_normalization_preserves_first_order_local_dispersion(self):
        e = static_probe()
        u, c, k, mu = e['u'], e['c'], e['k'], e['mu']
        old = sp.exp(-u)*sp.sqrt(mu*mu+c*c*sp.exp(-2*u)*k*k)
        self.assertEqual(sp.simplify(sp.diff(old, u).subs(u, 0)-e['correction']), 0)

    def test_clock_and_signal_from_same_dispersion(self):
        e = static_probe()
        self.assertEqual(sp.simplify(e['correction'].subs(e['k'], 0)), -e['mu'])
        self.assertEqual(sp.simplify(e['correction'].subs(e['mu'], 0)), -2*e['c']*e['k'])

    def test_nonrelativistic_limit_has_attractive_potential(self):
        e = static_probe()
        expansion = sp.series(e['omega0']+e['u']*e['correction'], e['k'], 0, 3).removeO()
        expected = e['mu']*(1-e['u'])+e['c']**2*e['k']**2/(2*e['mu'])*(1-3*e['u'])
        self.assertEqual(sp.simplify(expansion-expected), 0)

    def test_refraction_integral_and_static_delay(self):
        b, z, gravitational_radius, c = sp.symbols('b z radius_g c', positive=True)
        bending_integral = sp.integrate(2*gravitational_radius*b/(b*b+z*z)**sp.Rational(3, 2),
                                        (z, -sp.oo, sp.oo))
        self.assertEqual(bending_integral, 4*gravitational_radius/b)
        primitive = 2*gravitational_radius/c*sp.asinh(z/b)
        self.assertEqual(sp.simplify(sp.diff(primitive, z)
                                    -2*gravitational_radius/(c*sp.sqrt(b*b+z*z))), 0)

    def test_upper_arm_relative_phase_in_uniform_acceleration(self):
        mass, gravity, height, length, speed, hbar = sp.symbols(
            'mass gravity height length speed hbar', positive=True)
        e = static_probe()
        u0 = sp.Symbol('u0', real=True)
        energy = hbar*(e['omega0']+e['u']*e['correction'])
        energy = energy.subs(e['k'], 0).subs(e['mu'], mass*e['c']**2/hbar)
        difference = (energy.subs(e['u'], u0-gravity*height/e['c']**2)
                      -energy.subs(e['u'], u0))
        duration = length/speed
        phase = sp.simplify(-difference*duration/hbar)
        self.assertEqual(phase, -mass*gravity*(height*length)/(hbar*speed))

    def test_completion_determinant_and_volume(self):
        e = matter_completion()
        determinant = e['Q_inverse'].det()
        self.assertEqual(sp.factor(determinant+e['D'].det()*(1+e['chi'])/e['s']**2), 0)
        self.assertEqual(sp.simplify(determinant*e['volume']**2), -1)

    def test_completion_has_original_kinetic_ratios(self):
        e = matter_completion()
        C = e['volume']*e['Q_inverse']
        f, s, w = e['normalization'], e['s'], e['w']
        self.assertEqual(sp.simplify(C[0, 0]+f/s), 0)
        for i in range(3):
            self.assertEqual(sp.simplify(C[0, i+1]-f*w[i]), 0)
        self.assertEqual((C[1:4, 1:4]-f*s*e['D']).applyfunc(sp.simplify), sp.zeros(3))

    def test_second_order_normalization_needs_mixed_component_term(self):
        epsilon, trace_x, w_squared = sp.symbols('epsilon trace_X w_squared', real=True)
        f = sp.exp(-epsilon*trace_x)/sp.sqrt(1+epsilon**2*w_squared)
        quadratic = sp.series(f, epsilon, 0, 3).removeO()
        expected = 1-epsilon*trace_x+epsilon**2*(trace_x**2-w_squared)/2
        self.assertEqual(sp.expand(quadratic-expected), 0)

    def test_boost_cost_is_inverse_relative_clock_rate(self):
        e = clock_energy_comparison()
        self.assertEqual(sp.simplify(e['omega']/(e['s']*e['mu'])*e['relative_rate']), 1)
        beta2 = e['velocity']**2/(e['s']**2*e['c']**2*e['d'])
        self.assertEqual(sp.simplify(e['relative_rate']**2+beta2), 1)

    def test_static_probe_energy_is_not_source_creation_cost(self):
        e = clock_energy_comparison()
        self.assertEqual(e['omega'].subs(e['k'], 0), e['s']*e['mu'])
        self.assertEqual(e['phase_rate'].subs(e['k'], 0), e['s']*e['mu'])

    def test_weak_expansion_does_not_fix_boundary_cost(self):
        delta, rate, scale = sp.symbols('delta rate scale', positive=True)
        finite = scale*(1-rate)**4
        divergent = finite/rate**2
        for expression in (finite, divergent):
            self.assertEqual(sp.series(expression.subs(rate, 1-delta), delta, 0, 5).removeO(),
                             scale*delta**4)
        self.assertEqual(sp.limit(finite, rate, 0, dir='+'), scale)
        self.assertEqual(sp.limit(divergent, rate, 0, dir='+'), sp.oo)


if __name__ == '__main__':
    unittest.main()
