"""Проверки чётности, первичных связей и статического предела."""

import unittest

from background.амплитудная_связь_тетта_пси import (
    amplitude_constraints, parity_and_phase, weak_limit_and_static_variations,
    joint_energy_constraint, clock_dependence_selection,
    spatial_directional_connection,
    secondary_directional_constraint, stationary_full_constraint_pair,
    matter_euler_correction, curvature_feedback,
)


class AmplitudeConnectionTests(unittest.TestCase):
    def test_conjugation_preserves_added_interaction_and_phase_charge(self):
        result = parity_and_phase()
        self.assertEqual(result["conjugation_residual"], 0)
        self.assertEqual(result["charge_residual"], 0)
        self.assertEqual(result["vacuum_added_term"], 0)

    def test_momenta_and_legendre_transform_remain_consistent(self):
        result = amplitude_constraints()
        self.assertEqual(result["amplitude_primary_residual"], 0)
        self.assertEqual(result["clock_primary_momentum"], 0)
        self.assertEqual(result["energy_residual"], 0)
        self.assertEqual(result["amplitude_hessian_rank"], 1)

    def test_nonexact_connection_has_nonzero_constraint_bracket(self):
        result = amplitude_constraints()
        self.assertEqual(result["curvature_bracket"], result["curvature_expected"])
        self.assertNotEqual(result["curvature_bracket"], 0)
        self.assertEqual(result["static_rank_degeneracy"], 0)

    def test_static_equations_and_weak_quadratic_action_are_preserved(self):
        static, quadratic = weak_limit_and_static_variations()
        self.assertEqual(static, [0, 0, 0])
        self.assertEqual(quadratic, 0)

    def test_joint_legendre_transform_includes_theta_momentum(self):
        self.assertEqual(joint_energy_constraint(), 0)

    def test_preserving_energy_surface_removes_clock_dependence_of_connection(self):
        result = clock_dependence_selection()
        self.assertEqual(result["connection_clock_derivative"], 0)
        self.assertNotEqual(result["bulk_energy_extra_source"], 0)
        self.assertEqual(result["full_weight_residual"], 0)

    def test_connection_can_link_spatial_and_directional_theta_without_clock_velocity(self):
        result = spatial_directional_connection()
        self.assertEqual(result["clock_momentum"], 0)
        self.assertEqual(result["directional_primary_residual"], 0)
        self.assertEqual(result["kinetic_rank"], 2)
        self.assertNotEqual(result["curvature"], 0)

    def test_secondary_flow_is_fixed_by_primary_constraint_and_energy(self):
        self.assertEqual(secondary_directional_constraint(), 0)

    def test_stationary_phase_has_nonzero_primary_secondary_pair(self):
        result = stationary_full_constraint_pair()
        self.assertEqual(result["stationary_secondary"], 0)
        self.assertEqual(result["constraint_pair_residual"], 0)
        self.assertNotEqual(result["determinant"], 0)

    def test_matter_correction_is_obtained_by_variation_not_assigned(self):
        self.assertEqual(matter_euler_correction(), 0)

    def test_both_theta_feedback_components_follow_from_same_kinetic_term(self):
        result = curvature_feedback()
        self.assertEqual(result["spatial_residual"], 0)
        self.assertEqual(result["directional_residual"], 0)
        self.assertEqual(result["curvature_work"], 0)


if __name__ == "__main__":
    unittest.main()
