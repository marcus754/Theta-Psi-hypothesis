"""Проверки численного метода рядом с исходником."""
import unittest
import numpy as np
from эволюция_локального_источника import compiled, derivatives, evolve, profile_initial


class EvolutionTests(unittest.TestCase):
    def test_center_polynomial_parity(self):
        r = (np.arange(32)+.5)*.1
        fields = np.tile(r*r, (6, 1))
        fields[3] = r
        first, second = derivatives(fields, .1)
        np.testing.assert_allclose(first[[0, 1, 2, 4, 5], 0], .1, atol=1e-12)
        np.testing.assert_allclose(second[[0, 1, 2, 4, 5], 0], 2., atol=1e-12)
        self.assertAlmostEqual(first[3, 0], 1.)
        self.assertAlmostEqual(second[3, 0], 0.)

    def test_vacuum_is_stationary(self):
        r = (np.arange(32)+.5)*.1
        zeros = np.zeros((6, 32))
        rhs, _, _ = compiled()
        np.testing.assert_allclose(rhs(r, *zeros, *zeros, *zeros, *zeros, *zeros), 0.)

    def test_short_evolution_converges(self):
        coarse, _ = evolve(40, .5)
        fine, _ = evolve(80, .5)
        self.assertLess(fine['max_energy_error'], coarse['max_energy_error']/2)
        self.assertLess(fine['max_charge_error'], coarse['max_charge_error']/2)
        for name in ('local_energy_error', 'local_charge_error'):
            self.assertLess(max(x[name] for x in fine['history']),
                            max(x[name] for x in coarse['history'])/2)
        self.assertLess(fine['history'][-1]['s_min'], 1.)
        self.assertTrue(all(x > 0 for x in fine['history'][-1]['tensor_max']))

    def test_strong_source_remains_finite_on_short_interval(self):
        report, state = evolve(80, .5, amplitude=4, samples=11)
        self.assertTrue(np.isfinite(state).all())
        self.assertGreater(report['history'][-1]['s_min'], 0.)
        self.assertLess(report['history'][-1]['s_min'], .2)
        self.assertLess(report['max_energy_error'], .01)

    def test_invalid_parameters(self):
        for parameters in ({'amplitude': 0}, {'end': np.nan}, {'samples': 1},
                           {'step_divisor': 0}, {'outer': 4}):
            with self.assertRaises(ValueError):
                evolve(**parameters)

    def test_profile_initial_has_stationary_phase_rotation(self):
        radius = (np.arange(24)+.5)*.1
        data = dict(zeta=0, charge=2., basis=2, width_min=.5,
                    width_max=1., omega=.8, coefficients=[1., .2, .1, 0.,
                                                         .01, 0., .02, 0.])
        state = profile_initial(radius, data)
        self.assertEqual(state.shape, (2, 6, 24))
        np.testing.assert_allclose(state[1, 5], .8*state[0, 4])
        np.testing.assert_allclose(state[1, :5], 0.)
        self.assertTrue(np.all(state[0, 4] > 0))

    def test_rejects_profile_from_nonlocal_candidate(self):
        with self.assertRaises(ValueError):
            profile_initial(np.ones(4), dict(zeta=1))

    def test_profile_dilation_preserves_charge_by_frequency_scaling(self):
        radius = (np.arange(2000)+.5)*.01
        data = dict(zeta=0, charge=100., basis=2, width_min=.5,
                    width_max=1., omega=.8, coefficients=[1., .2, .1, 0.,
                                                         .01, 0., .02, 0.])
        charges = []
        for scale in (.9, 1., 1.1):
            state = profile_initial(radius, data, scale)
            q, v = state
            density = q[4]*v[5]/np.exp(-q[0])
            charges.append(4*np.pi*.01*np.sum(radius**2*density))
        np.testing.assert_allclose(charges, charges[1], rtol=2e-7)


if __name__ == '__main__':
    unittest.main()
