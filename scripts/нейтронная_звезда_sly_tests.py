"""Проверки физической модели нейтронной звезды SLy."""

import unittest

import numpy as np

from нейтронная_звезда_sly import (
    SOLAR_MASS,
    SlyEquationOfState,
    density_for_mass,
    exterior_rate,
    radial_signal_time,
    redshift_to_infinity,
    solve_phase_rewrite_of_tov,
    solve_tov,
)


class NeutronStarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eos = SlyEquationOfState()
        cls.density = density_for_mass(1.4, cls.eos)
        cls.tov = solve_tov(cls.density, cls.eos, samples=240)
        cls.phase = solve_phase_rewrite_of_tov(
            cls.density, cls.eos, samples=240,
        )

    def test_equation_of_state_is_continuous(self):
        for boundary in self.eos.boundaries[1:-1]:
            pair = boundary*np.array([1.0-1e-9, 1.0+1e-9])
            pressure = self.eos.pressure(pair)
            energy = self.eos.mass_energy_density(pair)
            self.assertLess(np.ptp(pressure)/np.mean(pressure), 3e-7)
            self.assertLess(np.ptp(energy)/np.mean(energy), 3e-7)

    def test_density_inversions(self):
        density = np.logspace(10, 18.5, 100)
        from_pressure = self.eos.density_from_pressure(
            self.eos.pressure(density),
        )
        from_enthalpy = self.eos.density_from_enthalpy(
            self.eos.enthalpy(density),
        )
        self.assertTrue(np.allclose(from_pressure, density, rtol=2e-13))
        # В наружной коре h-1 мало, поэтому обращение ограничено точностью
        # вычитания двух близких чисел с плавающей точкой.
        self.assertTrue(np.allclose(from_enthalpy, density, rtol=1e-7))

    def test_reference_mass_is_physical(self):
        self.assertAlmostEqual(self.phase.surface_mass/SOLAR_MASS, 1.4, places=5)
        self.assertGreater(self.phase.surface_radius/1000.0, 10.0)
        self.assertLess(self.phase.surface_radius/1000.0, 14.0)

    def test_phase_rewrite_matches_tov(self):
        self.assertLess(
            abs(self.phase.surface_mass/self.tov.surface_mass-1.0), 1e-5,
        )
        self.assertLess(
            abs(self.phase.surface_radius/self.tov.surface_radius-1.0), 1e-5,
        )
        self.assertLess(
            abs(self.phase.compactness/self.tov.compactness-1.0), 1e-5,
        )
        self.assertLess(
            np.max(np.abs(self.phase.lapse/self.tov.lapse-1.0)), 2e-5,
        )

    def test_causality_at_reference_density(self):
        density = np.logspace(10, np.log10(self.density), 200)
        sound = self.eos.sound_speed_squared(density)
        self.assertTrue(np.all((sound >= 0.0) & (sound < 1.0)))

    def test_exterior_signal_observables(self):
        radii = self.phase.surface_radius*np.array([1.0, 2.0, 10.0])
        rate = exterior_rate(self.phase, radii)
        self.assertAlmostEqual(rate[0], self.phase.lapse[-1], places=12)
        self.assertTrue(np.all(np.diff(rate) > 0.0))
        self.assertTrue(np.all(np.diff(redshift_to_infinity(rate)) < 0.0))
        total, delay = radial_signal_time(
            self.phase, self.phase.surface_radius, 100_000.0,
        )
        self.assertGreater(delay, 0.0)
        self.assertAlmostEqual(delay*1e6, 35.0114, places=3)
        self.assertGreater(total, (100_000.0-self.phase.surface_radius)/299_792_458.0)


if __name__ == "__main__":
    unittest.main()
