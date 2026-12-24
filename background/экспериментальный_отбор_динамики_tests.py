"""Проверки математических ограничений, отдельно от модели измерения."""

import unittest

import sympy as s

from . import экспериментальный_отбор_динамики as calc


class ExperimentalSelectionTests(unittest.TestCase):
    def zero(self, value):
        if isinstance(value, (list, tuple, s.MatrixBase)):
            for item in value:
                self.zero(item)
        else:
            self.assertEqual(s.simplify(value), 0)

    def test_exact_connection_and_curvature_contractions(self):
        for value in calc.connection_identity().values():
            self.zero(value)

    def test_invariant_coefficients(self):
        self.zero(calc.invariant_map())

    def test_three_independently_computed_speeds(self):
        self.zero(calc.published_map_checks())

    def test_rotation_from_source(self):
        for value in calc.rotation_response().values():
            self.zero(value)

    def test_static_postnewtonian_coefficient(self):
        for value in calc.static_second_order().values():
            self.zero(value)

    def test_clock_and_signal_share_operator(self):
        for value in calc.clock_signal_expansion().values():
            self.zero(value)

    def test_parameter_identifiability(self):
        ranks = calc.sensitivity_ranks()
        self.assertEqual(ranks["generic"], 4)
        self.assertEqual(ranks["zero_a"], 3)
        self.assertEqual(ranks["early_ranks"], [1, 2, 3, 4])

    def test_nonzero_acceleration_family(self):
        for value in calc.regular_near_luminal_family().values():
            self.zero(value)

    def test_actual_speed_interval(self):
        (lo, hi), (clo, chi) = calc.tensor_speed_interval()
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)
        self.assertLess(clo, 4)
        self.assertGreater(chi, 4)
        self.assertAlmostEqual(float(lo), -6e-15, delta=1e-27)
        self.assertAlmostEqual(float(hi), 1.4e-15, delta=1e-27)

    def test_quadrupole_normalization(self):
        self.zero(calc.tensor_power_ratio())

    def test_positive_tensor_does_not_select_vacuum_branch(self):
        result = calc.vacuum_causal_lift()
        self.zero(result["determinant"])
        self.zero(result["normalization"])
        self.zero([a-b for a, b in zip(result["characteristics"], result["expected"])])

    def test_exact_vacuum_operator(self):
        self.zero(calc.exact_vacuum_radial_check())

    def test_cosmological_comparison_from_lapse_constraint(self):
        self.zero(calc.homogeneous_gravity_ratio())


if __name__ == "__main__":
    unittest.main()
