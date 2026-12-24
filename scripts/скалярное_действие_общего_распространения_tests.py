"""Проверки действия, общего оператора и границ энергетического вывода."""
import unittest
import sympy as sp

from скалярное_действие_общего_распространения import (
    action_data, static_coefficient_condition, finite_energy_plateau,
)


class ScalarActionTests(unittest.TestCase):
    def test_full_static_family_fixes_constant_spatial_coefficient(self):
        result=static_coefficient_condition()
        self.assertEqual(len(result),1)
        self.assertEqual(set(result[0].values()),{0})

    def test_both_fields_have_same_characteristic_speed(self):
        e=action_data()
        theta_speed=-2*sp.diff(e['theta'],e['gq'])/sp.diff(e['theta'],e['qt'],2)
        psi_speed=-2*sp.diff(e['matter'],e['gp'])/sp.diff(e['matter'],e['pt'],2)
        self.assertEqual(sp.simplify(theta_speed-psi_speed),0)
        self.assertEqual(sp.simplify(psi_speed-e['c']**2/e['n']**2),0)

    def test_clock_follows_from_massive_dispersion(self):
        e=action_data()
        self.assertEqual(sp.factor(e['Cm']/e['Ct']-e['s']**2),0)

    def test_weak_source_matches_previously_checked_tensor_coupling(self):
        e=action_data()
        q=e['q']
        self.assertEqual(sp.series(e['Ct'],q,0,2).removeO(),1+8*q)
        self.assertEqual(sp.series(e['Cs'],q,0,2).removeO(),1)
        self.assertEqual(sp.series(e['Cm'],q,0,2).removeO(),1+4*q)

    def test_legendre_transform_gives_positive_terms(self):
        e=action_data()
        expected=(e['kappa']*(e['n']**2*e['qt']**2/e['c']**2+e['gq'])/2
                  +(e['Ct']*(e['pt']**2+e['zt']**2)
                    +e['c']**2*e['Cs']*(e['gp']+e['gz'])
                    +e['Cm']*e['mu']**2*(e['p']**2+e['z']**2))/2)
        self.assertEqual(sp.simplify(e['energy']-expected),0)

    def test_resting_matter_initially_drives_slowing(self):
        e=action_data()
        source=sp.diff(e['matter'],e['q']).subs(e['q'],0)
        expected=4*(e['pt']**2+e['zt']**2)-2*e['mu']**2*(e['p']**2+e['z']**2)
        self.assertEqual(sp.expand(source-expected),0)
        at_rest=source.subs({e['pt']:e['mu']*e['p'],e['zt']:0,e['z']:0})
        self.assertEqual(sp.expand(at_rest),2*e['mu']**2*e['p']**2)

    def test_inertial_distance_diverges_at_stopping_boundary(self):
        e=action_data()
        self.assertEqual(sp.factor(sp.diff(e['distance'],e['q'])-e['n']),0)
        self.assertEqual(sp.limit(e['distance'],e['q'],1,dir='-'),sp.oo)

    def test_relative_field_speed_is_bounded_by_local_energy(self):
        e=action_data()
        remainder=sp.simplify(e['energy']-e['kappa']*e['n']**2*e['qt']**2/(2*e['c']**2))
        expected=(e['kappa']*e['gq']/2
                  +(e['Ct']*(e['pt']**2+e['zt']**2)
                    +e['c']**2*e['Cs']*(e['gp']+e['gz'])
                    +e['Cm']*e['mu']**2*(e['p']**2+e['z']**2))/2)
        self.assertEqual(sp.simplify(remainder-expected),0)

    def test_total_energy_need_not_diverge_for_arbitrarily_slow_plateau(self):
        e=finite_energy_plateau()
        self.assertEqual(sp.limit(e['energy'],e['epsilon'],0,dir='+'),
                         e['kappa']*e['Iq']/2)


if __name__=='__main__':
    unittest.main()
