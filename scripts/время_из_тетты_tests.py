"""Проверки происхождения t и временной записи L_loc."""
import unittest

import sympy as sp

from время_из_тетты import bounded_local_evolution, relational_quantities
from время_из_тетты import source_clock_coefficients
from время_из_тетты import fixed_charge_energy
from время_из_тетты import exterior_asymptote
from время_из_тетты import collapsing_thin_shell
from время_из_тетты import integrate_collapsing_shell
from время_из_тетты import static_thin_shell_support
from время_из_тетты import moving_surface_signal_factors
from время_из_тетты import ingoing_accretion_observables
from время_из_тетты import integrate_accreting_event_horizon


class ThetaTimeTests(unittest.TestCase):
    def test_relative_rate_does_not_depend_on_label(self):
        result = relational_quantities()
        transformed = result['relative_rate'].subs({
            result['local']: result['transformed']['local'],
            result['reference']: result['transformed']['reference'],
        }, simultaneous=True)
        self.assertEqual(sp.simplify(transformed-result['relative_rate']), 0)

    def test_reference_clock_increment_is_label_invariant(self):
        result = relational_quantities()
        # dη' = J dη, N'_reference=N_reference/J.
        transformed_coefficient = (result['transformed']['reference']
                                   *result['jacobian'])
        self.assertEqual(sp.simplify(transformed_coefficient-result['reference']), 0)

    def test_time_derivative_is_label_invariant(self):
        result = relational_quantities()
        transformed = (result['transformed']['field_label']
                       /result['transformed']['reference'])
        self.assertEqual(sp.simplify(transformed-result['field_t']), 0)

    def test_compact_form_reproduces_local_action(self):
        result = relational_quantities()
        self.assertEqual(sp.expand(result['compact']-result['expanded']), 0)

    def test_label_action_reduces_to_reference_time_action(self):
        result = relational_quantities()
        difference = (result['label_density']
                      -result['reference']*result['expanded'])
        self.assertEqual(sp.simplify(difference), 0)

    def test_label_action_density_has_inverse_jacobian(self):
        result = relational_quantities()
        transformed = result['label_density'].subs({
            result['local']: result['transformed']['local'],
            result['field_label']: result['transformed']['field_label'],
        }, simultaneous=True)
        expected = result['label_density']/result['jacobian']
        self.assertEqual(sp.simplify(transformed-expected), 0)

    def test_bounded_local_change_stagnates_for_reference_observer(self):
        result = bounded_local_evolution()
        self.assertEqual(sp.limit(result['observer_speed'], result['rate'], 0,
                                  dir='+'), 0)


class SourceClockTests(unittest.TestCase):
    def test_label_density_and_clock_transform_together(self):
        e = source_clock_coefficients()
        for value in (e['density'], e['frequency'], e['signal_speed']):
            transformed = value.subs(e['label_map'], simultaneous=True)
            self.assertEqual(sp.simplify(e['J']*transformed-value), 0)

    def test_split_does_not_change_action_or_observables(self):
        e = source_clock_coefficients()
        for value in (e['density'], e['frequency'], e['signal_speed']):
            transformed = value.subs(e['split_map'], simultaneous=True)
            self.assertEqual(sp.simplify(transformed-value), 0)

    def test_weak_coefficients_match_independently_checked_tensor_coupling(self):
        e = source_clock_coefficients()
        actual = sp.series(e['density'].subs(e['weak_map']), e['u'], 0, 2).removeO()
        expected = ((1+4*e['u'])*e['derivative2']-e['gradient2']
                    -(1+2*e['u'])*e['mu']**2*e['amplitude2'])
        self.assertEqual(sp.expand(actual-expected), 0)
        clock = sp.series((e['frequency']/e['mu']).subs(e['weak_map']),
                          e['u'], 0, 2).removeO()
        signal = sp.series(e['signal_speed'].subs(e['weak_map']),
                           e['u'], 0, 2).removeO()
        self.assertEqual(sp.simplify(clock-(1-e['u'])), 0)
        self.assertEqual(sp.simplify(signal-(1-2*e['u'])), 0)

    def test_source_has_full_positive_local_energy_with_opposite_sign(self):
        e = source_clock_coefficients()
        local_energy = (e['Zt']*e['derivative2']/e['N']**2
                        +e['Zs']*e['gradient2']+e['Z0']*e['mu']**2*e['amplitude2'])
        self.assertEqual(sp.simplify(e['source_N']+local_energy), 0)


class FixedChargeTests(unittest.TestCase):
    def test_stationary_amplitude_is_minimum(self):
        e = fixed_charge_energy()
        point = {e['R']: sp.sqrt(e['amplitude2'])}
        self.assertEqual(sp.simplify(sp.diff(e['energy'], e['R']).subs(point)), 0)
        second = sp.simplify(sp.diff(e['energy'], e['R'], 2).subs(point))
        self.assertTrue(second.is_positive)

    def test_minimum_tracks_physical_clock_rate(self):
        e = fixed_charge_energy()
        self.assertEqual(sp.simplify(e['minimum']-e['Q']*e['mu']*e['rate']), 0)
        minimum_source = sp.diff(e['minimum'], e['N'])
        fixed_amplitude_source = sp.diff(e['energy'], e['N']).subs(
            e['R'], sp.sqrt(e['amplitude2']))
        self.assertEqual(sp.simplify(minimum_source-fixed_amplitude_source), 0)

    def test_observed_energy_is_invariant_under_label_change(self):
        e = fixed_charge_energy()
        J = sp.symbols('J', positive=True)
        changed = e['energy'].subs(
            {e['N']: e['N']/J, e['reference']: e['reference']/J}, simultaneous=True)
        self.assertEqual(sp.simplify(changed-e['energy']), 0)


class ExteriorAsymptoteTests(unittest.TestCase):
    def test_primitive_matches_exact_ray_speed(self):
        e = exterior_asymptote()
        self.assertEqual(sp.simplify(sp.diff(e['primitive'],e['epsilon'])
                                     -1/e['speed']),0)

    def test_positive_speed_and_linear_vanishing(self):
        e = exterior_asymptote()
        self.assertTrue(e['speed'].is_positive)
        self.assertEqual(e['near_speed'],e['c']/(8*e['a']))

    def test_inward_delay_diverges_logarithmically(self):
        e = exterior_asymptote()
        delay = e['primitive'].subs(e['epsilon'],e['a'])-e['primitive']
        self.assertEqual(sp.limit(delay,e['epsilon'],0,dir='+'),sp.oo)
        coefficient = sp.limit(delay/sp.log(e['a']/e['epsilon']),
                               e['epsilon'],0,dir='+')
        self.assertEqual(coefficient,8*e['a']/e['c'])

    def test_outward_delay_between_exterior_points_is_finite_positive(self):
        e = exterior_asymptote()
        delay = sp.simplify(e['primitive'].subs(e['epsilon'],2*e['a'])
                            -e['primitive'].subs(e['epsilon'],e['a']))
        self.assertTrue(delay.is_finite)
        self.assertTrue(delay.is_positive)


class CollapsingShellTests(unittest.TestCase):
    def test_external_rate_vanishes_but_proper_radial_speed_stays_finite(self):
        e = collapsing_thin_shell()
        substitutions = {e['rest_mass']: 1, e['mass']: sp.Rational(19, 20)}
        surface = e['surface_rate'].subs(substitutions)
        interior = e['interior_rate'].subs(substitutions)
        speed = e['speed_squared'].subs(substitutions)
        horizon = e['horizon'].subs(substitutions)
        self.assertEqual(sp.limit(surface, e['radius'], horizon, dir='+'), 0)
        self.assertEqual(sp.limit(interior, e['radius'], horizon, dir='+'), 0)
        self.assertTrue(sp.limit(speed, e['radius'], horizon, dir='+').is_positive)

    def test_surface_approaches_horizon_exponentially_in_external_time(self):
        e = collapsing_thin_shell()
        substitutions = {e['rest_mass']: 1, e['mass']: sp.Rational(19, 20)}
        ratio = (e['radius_time']/e['redshift']).subs(substitutions)
        horizon = e['horizon'].subs(substitutions)
        self.assertEqual(sp.limit(ratio, e['radius'], horizon, dir='+'), -1)

    def test_numeric_external_time_diverges_while_local_times_converge(self):
        result = integrate_collapsing_shell(gaps=(1e-2, 1e-4, 1e-6))
        rows = result['rows']
        self.assertGreater(rows[2]['exterior_time'], rows[1]['exterior_time'])
        self.assertGreater(rows[1]['exterior_time'], rows[0]['exterior_time'])
        self.assertLess(abs(rows[2]['proper_time']-rows[1]['proper_time']), 2e-4)
        self.assertLess(abs(rows[2]['interior_time']-rows[1]['interior_time']), 2e-4)
        self.assertLess(rows[2]['surface_rate'], rows[1]['surface_rate'])

    def test_static_shell_needs_divergent_tangential_pressure(self):
        e = static_thin_shell_support()
        density_limit = sp.limit(
            e['surface_density'], e['radius'], e['horizon'], dir='+'
        )
        pressure_limit = sp.limit(
            e['tangential_pressure'], e['radius'], e['horizon'], dir='+'
        )
        self.assertEqual(density_limit, 1/(8*sp.pi*e['mass']))
        self.assertEqual(pressure_limit, sp.oo)
        self.assertEqual(e['pressure_leading'], 1/(32*sp.pi*e['mass']))

    def test_infall_cancels_incoming_horizon_blueshift(self):
        e = moving_surface_signal_factors()
        incoming = sp.limit(
            e['incoming_frequency'], e['redshift'], 0, dir='+'
        )
        self.assertEqual(incoming, 1/(2*e['speed']))
        static = e['incoming_frequency'].subs(e['speed'], 0)
        self.assertEqual(static, 1/sp.sqrt(e['redshift']))

    def test_outgoing_signal_and_luminosity_vanish(self):
        e = moving_surface_signal_factors()
        frequency_slope = sp.limit(
            e['outgoing_frequency']/e['redshift'],
            e['redshift'], 0, dir='+'
        )
        luminosity_slope = sp.limit(
            e['outgoing_luminosity']/e['redshift']**2,
            e['redshift'], 0, dir='+'
        )
        self.assertEqual(frequency_slope, 1/(2*e['speed']))
        self.assertEqual(luminosity_slope, 1/(4*e['speed']**2))

    def test_signal_factors_equal_null_coordinate_rates(self):
        e = moving_surface_signal_factors()
        self.assertEqual(
            sp.simplify(e['outgoing_frequency']*e['outgoing_null_rate']),
            1,
        )
        self.assertEqual(
            sp.simplify(e['incoming_frequency']-e['incoming_null_rate']),
            0,
        )


class IngoingAccretionTests(unittest.TestCase):
    def test_incoming_clock_rate_stays_finite_at_two_m(self):
        e = ingoing_accretion_observables()
        limit = sp.limit(
            e['advanced_rate'], e['radius'], 2*e['mass'], dir='+'
        )
        self.assertEqual(limit, 1/(2*e['speed']))

    def test_accretion_closes_two_m_gap_in_proper_time(self):
        e = ingoing_accretion_observables()
        limit = sp.limit(
            e['gap_proper_rate'], e['radius'], 2*e['mass'], dir='+'
        )
        expected = -e['speed']-e['mass_rate']/e['speed']
        self.assertEqual(sp.simplify(limit-expected), 0)
        self.assertTrue(limit.is_negative)

    def test_two_m_is_only_stationary_outgoing_ray(self):
        e = ingoing_accretion_observables()
        at_two_m = e['outgoing_ray_rate'].subs(e['radius'], 2*e['mass'])
        self.assertEqual(at_two_m, 0)

    def test_growing_event_horizon_lies_outside_two_m_to_first_order(self):
        e = ingoing_accretion_observables()
        self.assertTrue(e['horizon_offset'].is_positive)
        first_order = sp.limit(
            e['quasistatic_residual']/e['mass_rate'],
            e['mass_rate'], 0, dir='+',
        )
        self.assertEqual(first_order, 0)

    def test_finite_accretion_event_horizon_is_outside_two_m(self):
        result = integrate_accreting_event_horizon()
        self.assertGreater(result['offset'].max(), 0.03)
        self.assertGreaterEqual(result['offset'].min(), -1e-9)
        self.assertLess(abs(result['offset'][-1]), 1e-10)


if __name__ == '__main__':
    unittest.main()
