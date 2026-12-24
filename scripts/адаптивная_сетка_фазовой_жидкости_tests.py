"""Проверки перестраиваемой сетки фазовой жидкости."""

import unittest

import numpy as np

from адаптивная_сетка_фазовой_жидкости import adapt, evolve_adaptive
from совместная_фазовая_жидкость import CoupledPhaseFluid


class AdaptivePhaseGridTests(unittest.TestCase):
    def setUp(self):
        self.model = CoupledPhaseFluid(cells=100)
        self.state, _ = self.model.moving_state(2.0, peak_velocity=0.08)

    def particle_integral(self, state):
        density, _ = self.model.unpack(state)
        _, volumes = self.model.cell_geometry()
        return float(np.dot(density, volumes))

    def phase_difference(self, state):
        _, gradient = self.model.unpack(state)
        edges, _ = self.model.cell_geometry()
        return float(np.dot(gradient, np.diff(edges)))

    def test_remap_preserves_particle_number_and_phase_difference(self):
        particles = self.particle_integral(self.state)
        phase = self.phase_difference(self.state)
        moved = adapt(self.model, self.state)
        self.assertAlmostEqual(self.particle_integral(moved), particles, places=13)
        self.assertAlmostEqual(self.phase_difference(moved), phase, places=13)

    def test_grid_concentrates_inside_matter(self):
        before = self.model.observe(self.state)
        old_spacing = np.min(np.diff(self.model.radius))
        moved = adapt(self.model, self.state)
        after = self.model.observe(moved)
        self.assertLess(np.min(np.diff(self.model.radius)), old_spacing)
        self.assertTrue(np.all(np.isfinite(moved)))
        self.assertLess(abs(after["mass"]/before["mass"]-1), 5e-4)
        self.assertLess(
            abs(after["central_rate"]/before["central_rate"]-1), 5e-3,
        )

    def test_short_adaptive_evolution_is_regular(self):
        result = evolve_adaptive(
            self.model, self.state, end=0.1, samples=3,
            regrid_interval=0.05,
        )
        self.assertTrue(result["complete"])
        self.assertLess(result["particle_error"], 2e-12)
        self.assertLess(result["mass_error"], 2e-3)


if __name__ == "__main__":
    unittest.main()
