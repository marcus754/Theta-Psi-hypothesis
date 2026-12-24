"""Проверки общего фазового источника и совместного отклика v,χ."""

import unittest

import numpy as np

from background.направленный_отклик_с_массовой_связью import (
    OrientedSnapshot, phase_legendre_transform,
    rotational_normalization, spatial_source_from_same_phase,
    joint_variation_residuals,
)


class OrientedResponseTests(unittest.TestCase):
    def test_phase_hamiltonian_is_legendre_transform(self):
        data = phase_legendre_transform()
        self.assertEqual(data["hamiltonian_residual"], 0)
        self.assertEqual(data["kinetic_matrix_determinant"], 1)

    def test_no_flow_does_not_rotate_theta(self):
        model = OrientedSnapshot(phase_gradient=0)
        report = model.report(model.solve())
        self.assertLess(abs(report["minimum_orientation"]), 1e-12)
        self.assertLess(abs(report["maximum_orientation"]), 1e-12)

    def test_directional_sign_and_weight_follow_rotational_correspondence(self):
        result = rotational_normalization()
        self.assertEqual(result["precession_residual"], 0)
        self.assertEqual(
            result["orientation_coefficient"]+result["newtonian_coefficient"], 0
        )

    def test_spatial_source_comes_from_same_phase_not_separate_light_law(self):
        result = spatial_source_from_same_phase()
        self.assertEqual(result["source_residual"], 0)
        self.assertEqual(result["cold_on_shell_source"], 0)

    def test_joint_constraints_follow_from_same_action(self):
        self.assertEqual(joint_variation_residuals(), [0, 0])

    def test_reversing_flow_reverses_orientation_not_mass(self):
        positive, negative = OrientedSnapshot(), OrientedSnapshot(phase_gradient=-.3)
        left, right = positive.solve(), negative.solve()
        radius = np.linspace(0, positive.outer_radius, 500)
        np.testing.assert_allclose(left.sol(radius)[0], right.sol(radius)[0], atol=1e-10)
        np.testing.assert_allclose(left.sol(radius)[2], -right.sol(radius)[2], atol=1e-10)
        self.assertGreater(positive.report(left)["maximum_orientation"], .01)

    def test_mass_balance_and_boundary_convergence(self):
        model = OrientedSnapshot()
        report = model.report(model.solve())
        other = OrientedSnapshot(outer_radius=200.)
        refined = other.report(other.solve())
        self.assertLess(abs(report["relative_mass_gap"]), 1e-7)
        self.assertLess(abs(refined["relative_mass_gap"]), 1e-7)
        for key in ("energy", "central_rate", "maximum_orientation"):
            self.assertLess(abs(report[key]-refined[key]), 1e-7)
        self.assertGreater(report["minimum_outward_speed"], 0)


if __name__ == "__main__":
    unittest.main()
