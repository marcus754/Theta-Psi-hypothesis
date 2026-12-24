"""Отдельные проверки сокращений инвариантов и совместной динамики."""

import unittest

import sympy as s

from . import сокращение_динамики_по_симметриям as calculation


class SymmetryReductionTests(unittest.TestCase):
    def assert_zero(self, value):
        if isinstance(value, s.MatrixBase):
            self.assertTrue(all(s.simplify(v) == 0 for v in value))
        else:
            self.assertEqual(s.simplify(value), 0)

    def test_odd_divergence_all_jets(self):
        self.assert_zero(calculation.odd_divergence())

    def test_weighted_odd_exact_normalization(self):
        self.assert_zero(calculation.weighted_odd_variation())

    def test_complete_phase_redefinition(self):
        result = calculation.phase_redefinition()
        self.assert_zero(result["quadratic_residual"])
        self.assert_zero(result["spatial_obstruction"]
                         - result["obstruction_expected"])
        self.assert_zero(result["temporal_schur"]-result["schur_expected"])

    def test_linear_phase_boundary(self):
        self.assert_zero(calculation.phase_redefinition_boundary())

    def test_homogeneous_geometry(self):
        for value in calculation.homogeneous_geometry().values():
            self.assert_zero(value)

    def test_homogeneous_hessian(self):
        matrix, residual = calculation.homogeneous_hessian()
        self.assertEqual(matrix.shape, (3, 3))
        self.assert_zero(residual)

    def test_legendre_and_constraint(self):
        for value in calculation.homogeneous_legendre().values():
            self.assert_zero(value)

    def test_noether_and_charge(self):
        for value in calculation.homogeneous_noether().values():
            self.assert_zero(value)

    def test_matter_characteristics(self):
        result = calculation.matter_characteristics()
        self.assert_zero(result["determinant_residual"])
        u = s.Symbol("u")
        self.assert_zero(result["minimal"]-2*(u-1)**2)

    def test_full_auxiliary_reduction(self):
        for value in calculation.gravity_auxiliary_reduction().values():
            self.assert_zero(value)

    def test_distinct_regular_spectra(self):
        first, second = calculation.numerical_spectra()
        self.assertEqual(first[:3], (s.Rational(1, 2), s.Rational(1, 2),
                                    s.Rational(1, 14)))
        self.assertEqual(second[:3], (s.Rational(1, 3), s.Rational(5, 12),
                                     s.Rational(1, 63)))
        self.assertTrue(all(value > 0 for row in (first, second) for value in row))

    def test_all_twelve_orientation_momenta(self):
        for value in calculation.momentum_tensor():
            self.assert_zero(value)

    def test_global_phase_is_not_conjugation(self):
        for value in calculation.vacuum_phase_linear_term().values():
            self.assert_zero(value)

    def test_twist_square(self):
        self.assert_zero(calculation.twist_square())

    def test_poisson_source_sign(self):
        for value in calculation.static_source_sign().values():
            self.assert_zero(value)

    def test_full_vacuum_rank_and_tensor_normalization(self):
        result = calculation.vacuum_kinetic_hessian()
        self.assert_zero(result["null_rows"])
        self.assertEqual(result["rank"], 11)
        self.assert_zero(result["tensor_residual"])


if __name__ == "__main__":
    unittest.main()
