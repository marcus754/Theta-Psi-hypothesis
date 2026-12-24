"""Проверки совместной динамики Θ и фазовой жидкости Ψ."""

import unittest

import numpy as np

from совместная_фазовая_жидкость import (
    CoupledPhaseFluid,
    evolve,
    evolve_conservative,
)


class CoupledPhaseFluidTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = CoupledPhaseFluid(cells=180, outer=2.0)
        cls.state, cls.star = cls.model.stationary_state(1.6)

    def test_primitive_recovery_round_trip(self):
        n = np.array([0.01, 0.1, 0.4])
        velocity = np.array([0.0, 0.2, 0.6])
        scale = np.array([1.0, 1.2, 1.8])
        h = 1.0+2.0*n
        lorentz = 1/np.sqrt(1-velocity**2)
        conserved = scale*n*lorentz
        gradient = scale*h*lorentz*velocity
        found = self.model.primitives(conserved, gradient, scale)
        np.testing.assert_allclose(found[0], n, rtol=2e-13, atol=2e-14)
        np.testing.assert_allclose(found[3], velocity, rtol=2e-13)

    def test_stationary_constraints_match_reference(self):
        data = self.model.constraints(self.state)
        inside = (self.model.radius > 4*self.model.dr)
        inside &= self.model.radius < self.star.surface_radius-4*self.model.dr
        reference_scale = np.interp(
            self.model.radius, self.star.radius, self.star.radial_scale,
        )
        reference_rate = np.interp(
            self.model.radius, self.star.radius, self.star.lapse,
        )
        self.assertLess(np.max(np.abs(
            data["radial_scale"][inside]/reference_scale[inside]-1
        )), 8e-4)
        self.assertLess(np.max(np.abs(
            data["rate"][inside]/reference_rate[inside]-1
        )), 2e-3)

    def test_stationary_rhs_is_small_inside_matter(self):
        result = self.model.unpack(self.model.rhs(0.0, self.state))
        inside = self.model.radius < self.star.surface_radius-4*self.model.dr
        self.assertLess(np.max(np.abs(result[0, inside])), 1e-12)
        self.assertLess(np.max(np.abs(result[1, inside])), 8e-3)

    def test_short_stationary_evolution_preserves_number_and_mass(self):
        result = evolve(self.model, self.state, end=0.03, samples=3, rtol=1e-6)
        self.assertLess(result["particle_error"], 2e-5)
        self.assertLess(result["mass_error"], 2e-4)

    def test_conservative_rhs_has_zero_particle_boundary_flux(self):
        moving, _ = self.model.moving_state(1.6, peak_velocity=0.08)
        density_rate = self.model.unpack(
            self.model.rhs_conservative(0.0, moving)
        )[0]
        _, volumes = self.model.cell_geometry()
        self.assertAlmostEqual(float(np.dot(volumes, density_rate)), 0.0, places=12)

    def test_fixed_step_evolution_preserves_particle_number(self):
        moving, _ = self.model.moving_state(1.6, peak_velocity=0.03)
        result = evolve_conservative(
            self.model, moving, end=0.02, samples=2, courant=0.2,
        )
        self.assertTrue(result["complete"])
        self.assertLess(result["particle_error"], 2e-13)
        self.assertLess(
            result["final"]["negative_particle_fraction"], 3e-6,
        )


if __name__ == "__main__":
    unittest.main()
