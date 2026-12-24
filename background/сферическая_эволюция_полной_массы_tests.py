"""Проверки вариаций устранённого поля и балансов при эволюции."""

import unittest

import numpy as np

from background.скалярная_ветвь_с_полной_массой import solve_bound_state
from background.сферическая_эволюция_полной_массы import RadialHamiltonian


class FullMassEvolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bound = solve_bound_state(.1, tolerance=1e-10)

    def test_discrete_energy_equals_far_mass(self):
        model = RadialHamiltonian(128)
        state = model.initial_bound_state(self.bound, inward_phase=.3)
        energy, far = model.energy_and_mass(state)
        self.assertLess(abs(energy-far)/energy, 1e-10)

    def test_eliminated_hamiltonian_generates_both_matter_equations(self):
        model = RadialHamiltonian(40, 30.)
        state = model.initial_bound_state(self.bound, inward_phase=.3)
        psi_dot, momentum_dot = model.unpack(model.rhs(0, state))
        for component, cell in ((0, 2), (0, 8), (1, 4), (1, 10)):
            for sector in (0, 1):
                index = (sector*2+component)*model.cells+cell
                perturbation = np.zeros_like(state)
                perturbation[index] = 1e-6
                derivative = (
                    model.energy_and_mass(state+perturbation)[0]
                    -model.energy_and_mass(state-perturbation)[0]
                )/2e-6
                expected = model.volume[cell]*(
                    -momentum_dot[component, cell] if sector == 0
                    else psi_dot[component, cell]
                )
                self.assertLess(abs(derivative-expected), 2e-7)

    def test_inward_flow_preserves_energy_charge_and_mass(self):
        model = RadialHamiltonian(128)
        state = model.initial_bound_state(self.bound, inward_phase=.03)
        energy0, _ = model.energy_and_mass(state)
        charge0 = model.charge(state)
        evolution = model.evolve(state, end=8.)
        self.assertTrue(evolution.success)
        final = evolution.y[:, -1]
        energy1, mass1 = model.energy_and_mass(final)
        self.assertLess(abs(energy1/energy0-1), 1e-7)
        self.assertLess(abs(model.charge(final)/charge0-1), 1e-7)
        self.assertLess(abs(mass1/energy1-1), 1e-10)
        self.assertLess(model.charge_radius(final), model.charge_radius(state))

    def test_stationary_state_error_decreases_under_grid_refinement(self):
        errors = []
        for cells in (128, 256):
            model = RadialHamiltonian(cells)
            initial = model.initial_bound_state(self.bound)
            evolution = model.evolve(initial, end=5.)
            self.assertTrue(evolution.success)
            psi0, _ = model.unpack(initial)
            psi1, _ = model.unpack(evolution.y[:, -1])
            amplitude0 = np.sqrt(np.sum(psi0**2, axis=0))
            amplitude1 = np.sqrt(np.sum(psi1**2, axis=0))
            errors.append(np.max(abs(amplitude1-amplitude0)))
        self.assertLess(errors[1], .4*errors[0])


if __name__ == "__main__":
    unittest.main()
