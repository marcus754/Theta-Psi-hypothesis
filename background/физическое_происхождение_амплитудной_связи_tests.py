"""Проверки отрицательного результата без построения новых действий."""

import unittest
import sympy as sp

from background import физическое_происхождение_амплитудной_связи as model


class PhysicalOriginTests(unittest.TestCase):
    def assert_zero(self,value):
        if isinstance(value,sp.MatrixBase):
            self.assertEqual(value,sp.zeros(*value.shape))
        else:
            self.assertEqual(value,0)

    def test_relative_scale_requires_reference_but_is_basis_covariant(self):
        for value in model.relative_spatial_scale().values():
            self.assert_zero(value)

    def test_process_rapidity_changes_with_process_at_fixed_theta(self):
        values=model.process_direction_comparison()
        self.assert_zero(values["mass_shell"])
        self.assert_zero(values["velocity_norm"])
        self.assert_zero(values["gamma"]-values["gamma_expected"])

    def test_self_phase_choice_changes_symbol_to_positive_theta(self):
        for value in model.self_phase_axis().values():
            self.assert_zero(value)

    def test_self_phase_choice_requires_full_theta_variation(self):
        for value in model.phase_axis_variation().values():
            self.assert_zero(value)

    def test_process_velocity_variation_preserves_normalization(self):
        for value in model.process_velocity_variation().values():
            self.assert_zero(value)

    def test_equal_causal_operator_does_not_recover_unique_theta(self):
        for value in model.fixed_causal_form_family().values():
            self.assert_zero(value)

    def test_amplitude_transport_already_follows_from_phase_current(self):
        self.assert_zero(model.phase_flux_transport())

    def test_amplitude_need_not_change_when_lapse_changes(self):
        for value in model.circular_process_without_connection().values():
            self.assert_zero(value)

    def test_history_dependence_without_new_amplitude_connection(self):
        values=model.amplitude_cycle_without_connection()
        self.assert_zero(values["equation_residual"])
        self.assert_zero(values["charge_residual"])
        self.assert_zero(values["energy_ratio_residual"])
        self.assertEqual(values["numeric_energy_ratio"],sp.Rational(17,8))
        self.assertEqual(values["numeric_amplitude_squared"],4)
        self.assertEqual(values["numeric_phase_rate"],sp.Rational(1,4))

    def test_curvature_invariant_is_not_component_or_transport_law(self):
        for value in model.curvature_and_reparametrization().values():
            self.assert_zero(value)

    def test_actual_transport_contains_canonical_momentum(self):
        self.assert_zero(model.actual_amplitude_transport())

    def test_known_mode_comparison_does_not_give_real_curved_connection(self):
        for value in model.normalized_mode_connection().values():
            self.assert_zero(value)


if __name__=="__main__":
    unittest.main()
