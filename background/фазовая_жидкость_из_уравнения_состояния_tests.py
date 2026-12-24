"""Проверки восстановления фазовой жидкости из уравнения состояния."""

import unittest

import sympy as sp

from фазовая_жидкость_из_уравнения_состояния import (
    causal_quadratic_polytrope,
    generic_polytrope,
    joint_phase_block,
)


class PhaseFluidTests(unittest.TestCase):
    def test_generic_polytrope_satisfies_first_law(self):
        result = generic_polytrope()
        n = result["n"]
        self.assertEqual(
            sp.simplify(sp.diff(result["energy"], n)-result["chemical"]), 0,
        )
        self.assertEqual(
            sp.simplify(
                result["pressure"]
                -(n*result["chemical"]-result["energy"])
            ),
            0,
        )

    def test_gamma_two_has_physical_zero_pressure_surface(self):
        result = causal_quadratic_polytrope()
        self.assertEqual(result["surface_pressure"], 0)
        self.assertEqual(result["surface_density"], 0)
        self.assertEqual(
            sp.simplify(
                result["energy"]
                -(result["h"]**2-result["mass"]**2)
                /(4*result["stiffness"])
            ),
            0,
        )

    def test_gamma_two_sound_speed_is_subluminal(self):
        result = causal_quadratic_polytrope()
        expected = (result["h"]-result["mass"])/result["h"]
        self.assertEqual(
            sp.simplify(result["sound_speed_squared"]-expected), 0,
        )

    def test_theta_and_phase_are_variations_of_same_fluid_block(self):
        result = joint_phase_block()
        self.assertEqual(
            result["reciprocity"], {"f": 0, "p": 0, "w": 0},
        )

    def test_phase_variation_is_particle_current(self):
        result = joint_phase_block()
        self.assertEqual(result["current_identities"], {"time": 0, "radial": 0})


if __name__ == "__main__":
    unittest.main()
