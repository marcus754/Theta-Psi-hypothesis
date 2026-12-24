"""Проверки внешней сферической ветви в площадном радиусе."""

import unittest

import sympy as sp

from внешний_сферический_вакуум import (
    areal_zero_transfer_reduction,
    radial_relabeling_covariance,
)


class ArealVacuumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = areal_zero_transfer_reduction()

    def test_reduction_comes_from_original_variations(self):
        result = self.result
        self.assertEqual(result["clock_equation_residual"], 0)
        self.assertEqual(result["radial_equation_residual"], 0)
        self.assertEqual(result["transfer_equation_residual"], 0)

    def test_all_vacuum_equations_hold_for_one_mass(self):
        result = self.result
        self.assertEqual(result["solution_residuals"], (0, 0, 0, 0))
        self.assertEqual(result["solution_mass_residual"], 0)

    def test_mass_is_radial_scale_without_metric_assumption(self):
        result = self.result
        symbols = result["symbols"]
        expected = (
            symbols["R"]/2*(1-1/symbols["L"]**2)
        )
        self.assertEqual(
            sp.simplify(result["mass_length"]-expected),
            0,
        )

    def test_full_action_preserves_form_under_radial_relabeling(self):
        result = radial_relabeling_covariance()
        for residual in result.values():
            self.assertEqual(residual, 0)


if __name__ == "__main__":
    unittest.main()
