"""Независимые проверки масштабных выводов для L_loc."""
import unittest

import sympy as sp

from границы_изолированного_источника import (
    charged_path_time, concentrating_family, uniform_dilation,
)


class IsolatedSourceBoundsTests(unittest.TestCase):
    def test_stationary_uniform_scale_is_locally_positive(self):
        result = uniform_dilation()
        expected_virial = (result['gradient']+3*result['potential'])/3
        self.assertEqual(result['virial_charge'], expected_virial)
        self.assertEqual(result['curvature'],
                         4*result['gradient']+18*result['potential'])

    def test_concentrating_fixed_charge_family_has_vanishing_energy(self):
        result = concentrating_family()
        epsilon = result['epsilon']
        self.assertTrue(all(sp.limit(term, epsilon, 0, dir='+') == 0
                            for term in result['orders'].values()))
        self.assertEqual(sp.limit(result['upper_shape'], epsilon, 0, dir='+'), 0)

    def test_energy_upper_bound_vanishes_with_minimum_rate(self):
        result = concentrating_family()
        rate = sp.Symbol('z', positive=True)
        expression = result['upper_shape'].subs(result['minimum_rate'], rate)
        self.assertEqual(sp.limit(expression, rate, 0, dir='+'), 0)

    def test_charged_compression_needs_infinite_family_time(self):
        result = charged_path_time()
        epsilon = result['epsilon']
        self.assertEqual(sp.limit(result['elapsed_lower'], epsilon, 0, dir='+'), sp.oo)

if __name__ == '__main__':
    unittest.main()
