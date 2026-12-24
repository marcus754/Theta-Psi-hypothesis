"""Проверки предельной симметрии Θ–Ψ."""
import unittest

import sympy as sp

from симметрия_предельных_режимов import (
    directional_cone,
    intrinsic_measure,
    particle_legendre_transform,
    process_rate,
    scalar_wall,
    spatial_measure_source,
)


class LimitingSymmetryTests(unittest.TestCase):
    def test_covector_cone_reproduces_polynomial(self):
        result = directional_cone()
        difference = result['s']**2*result['covector']-result['polynomial']
        self.assertEqual(sp.expand(difference), 0)

    def test_ray_velocity_lies_on_same_boundary(self):
        result = directional_cone()
        self.assertEqual(sp.simplify(result['ray_boundary']), 0)

    def test_stopping_load_is_additive(self):
        result = process_rate()
        expected = result['u']+result['rapidity_load']
        self.assertEqual(sp.expand_log(result['stopping_load'], force=True), expected)

    def test_redistribution_preserves_process_rate(self):
        result = process_rate()
        self.assertEqual(sp.simplify(result['shifted']-result['rate']), 0)

    def test_particle_hamiltonian_has_inverse_rate_boundary(self):
        result = particle_legendre_transform()
        self.assertEqual(sp.simplify(result['hamiltonian']-result['expected']), 0)

    def test_scalar_wall_is_massless_and_quartic_at_vacuum(self):
        result = scalar_wall()
        self.assertEqual(result['potential'].subs(result['u'], 0), 0)
        self.assertEqual(sp.diff(result['potential'], result['u'], 2).subs(
            result['u'], 0), 0)
        coefficient = sp.expand(result['series'].removeO()).coeff(result['u'], 4)
        self.assertEqual(coefficient, result['scale']/12)

    def test_scalar_wall_is_convex_from_the_vacuum(self):
        result = scalar_wall()
        second = sp.diff(result['potential'], result['u'], 2)
        expected = 2*result['scale']*(sp.cosh(result['u'])-1)
        self.assertEqual(sp.simplify(second-expected), 0)

    def test_scalar_wall_has_inverse_rate_boundary(self):
        result = scalar_wall()
        self.assertEqual(result['strong_limit'], result['scale'])

    def test_minimal_even_family_is_unique_up_to_scale(self):
        result = scalar_wall()
        self.assertEqual(len(result['unique']), 1)
        solution = result['unique'][0]
        a = next(symbol for symbol in result['family'].free_symbols
                 if symbol.name == 'a')
        b = next(symbol for symbol in result['family'].free_symbols
                 if symbol.name == 'b')
        q = next(symbol for symbol in result['family'].free_symbols
                 if symbol.name == 'q')
        self.assertEqual(solution[b], -a)
        self.assertEqual(solution[q], -a/2)

    def test_intrinsic_measure_reproduces_gauge_action(self):
        result = intrinsic_measure()
        self.assertEqual(sp.simplify(result['local']-result['gauge']), 0)

    def test_tensor_volume_adds_trace_source(self):
        result = spatial_measure_source()
        trace = result['trace']
        self.assertEqual(sp.diff(result['minimal'], trace), 0)
        self.assertEqual(sp.diff(result['tensor_volume'], trace).subs(trace, 0), 1)


if __name__ == '__main__':
    unittest.main()
