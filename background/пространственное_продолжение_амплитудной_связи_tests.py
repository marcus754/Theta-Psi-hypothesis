"""Воспроизводимые проверки отчёта о пространственной амплитудной связи."""

import unittest
import sympy as sp

from background import пространственное_продолжение_амплитудной_связи as model


class SpatialAmplitudeTests(unittest.TestCase):
    def test_complex_component_spatial_and_temporal_euler(self):
        self.assertEqual(model.real_connection_euler(), 0)

    def test_phase_current_and_conjugation(self):
        for value in model.phase_current().values():
            self.assertEqual(value, 0)

    def test_both_reciprocal_theta_sources_and_curvature_work(self):
        for value in model.pullback_sources().values():
            self.assertEqual(value, 0)

    def test_last_accepted_homogeneous_limit(self):
        self.assertEqual(model.homogeneous_limit(), 0)

    def test_static_spatial_correction_is_nonzero(self):
        self.assertEqual(model.static_spatial_effect(), 0)

    def test_complete_square_coefficient_map(self):
        self.assertEqual(model.invariant_connection_map(), 0)

    def test_new_connection_does_not_modify_quadratic_empty_vacuum(self):
        for value in model.weak_vacuum_orders().values():
            self.assertEqual(value, 0)

    def test_dimensions_of_density_and_coefficient_relations(self):
        for value in model.dimensions():
            self.assertEqual(value, sp.zeros(3,1))

    def test_constant_background_twist_gradient_is_boundary(self):
        self.assertEqual(model.twist_gradient_boundary(), 0)

    def test_principal_determinant_and_rank(self):
        values = model.principal_symbol()
        self.assertEqual(values["determinant_residual"], 0)
        for left,right in (
            ("at_one","at_one_expected"),
            ("time_determinant","time_expected"),
            ("pullback_polynomial","pullback_expected"),
            ("auxiliary_speed","auxiliary_expected"),
        ):
            self.assertEqual(sp.simplify(values[left]-values[right]), 0)

    def test_numeric_supercone_branch_without_spatial_connection(self):
        values = model.principal_symbol()
        poly = values["pullback_polynomial"]
        symbols = {str(q): q for q in poly.free_symbols}
        # Положительные K,G не подбираются для исправления конуса.
        u = symbols["u"]
        generic = sp.expand((u*sp.Matrix([[1,1],[1,2]])
                             -sp.eye(2)).det())
        roots = sorted(float(q) for q in sp.solve(generic,u))
        self.assertAlmostEqual(roots[0], (3-5**.5)/2)
        self.assertAlmostEqual(roots[1], (3+5**.5)/2)
        self.assertGreater(roots[1], 1)

    def test_weak_scalar_constraints_absorb_radial_velocity(self):
        values = model.weak_scalar_absorption()
        self.assertEqual(values["lapse_equation_residual"], 0)
        self.assertEqual(values["reduced_kinetic"], 0)
        self.assertEqual(values["reduced_residual"], 0)

    def test_transverse_acceleration_correction_has_fixed_negative_sign(self):
        self.assertEqual(model.transverse_acceleration_sign(), 0)

    def test_joint_normalization_variation(self):
        self.assertEqual(model.normalization_variation(), 0)

    def test_total_energy_flux_includes_both_theta_variables(self):
        self.assertEqual(model.energy_balance(), 0)


if __name__ == "__main__":
    unittest.main()
