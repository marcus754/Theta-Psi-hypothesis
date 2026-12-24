"""Проверка вариационной дискретизации и локального переноса заряда."""
import unittest
import numpy as np
from сферическая_эволюция_скалярного_действия import RadialAction, evolve


class RadialActionTests(unittest.TestCase):
    def setUp(self):
        self.model=RadialAction(24,8.)
        rng=np.random.default_rng(1729)
        self.y=rng.normal(0,.03,(6,24))
        self.y[0]=rng.uniform(.05,.25,24)
        self.y=self.y.ravel()

    def test_energy_generates_all_hamilton_equations(self):
        model=self.model
        rhs=model.rhs(0,self.y).reshape(6,24)
        expected=np.concatenate((-rhs[3:]*model.volume,rhs[:3]*model.volume)).ravel()
        step=1e-6
        for index in (0,7,24,43,48,68,72,89,96,113,120,141):
            plus,minus=self.y.copy(),self.y.copy()
            plus[index]+=step
            minus[index]-=step
            numerical=(model.observe(plus)['energy']-model.observe(minus)['energy'])/(2*step)
            self.assertAlmostEqual(numerical,expected[index],delta=2e-7)

    def test_charge_conserved_in_every_cell_with_face_flux(self):
        residual=self.model.local_charge_residual(self.y)
        self.assertLess(np.max(np.abs(residual)),1e-14)

    def test_initial_layer_moves_inward(self):
        model=RadialAction(64)
        initial=model.initial()
        next_state=initial+1e-5*model.rhs(0,initial)
        self.assertLess(model.observe(next_state)['charge_radius'],
                        model.observe(initial)['charge_radius'])

    def test_evolution_preserves_energy_and_charge(self):
        result=evolve(cells=48,end=2.)
        self.assertLess(result['energy_error'],1e-7)
        self.assertLess(result['charge_error'],1e-7)
        self.assertLess(result['final']['charge_radius'],result['initial']['charge_radius'])
        self.assertLess(result['min_s'],1.)
        self.assertFalse(result['threshold_reached'])
        self.assertFalse(result['lower_threshold_reached'])

    def test_zero_amplitude_rejected_before_relative_errors(self):
        with self.assertRaises(ValueError):
            evolve(amplitude=0.)
        with self.assertRaises(ValueError):
            evolve(q_limit=1.)


if __name__=='__main__':
    unittest.main()
