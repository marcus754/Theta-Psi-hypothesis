"""Проверки вывода поля медленно вращающегося источника Θ–Ψ."""

import unittest

import sympy as sp

from вращающийся_источник_тензорного_кандидата import (
    axis_precession,
    far_rotation_field,
    linear_source_equation,
    orbital_precession,
    packet_hamiltonian,
    stationary_current_moment,
)


class RotatingSourceTests(unittest.TestCase):
    def test_green_function_normalization_follows_field_equation(self):
        result = linear_source_equation()
        expected = -4 * result["gravitation"] / result["c"]**3
        self.assertEqual(result["green_coefficient"], expected)

    def test_stationarity_removes_symmetric_current_dipole(self):
        result = stationary_current_moment()
        self.assertEqual(result["symmetric_part"], sp.zeros(3))

    def test_current_dipole_is_exactly_angular_momentum(self):
        result = stationary_current_moment()
        self.assertEqual(
            result["reconstructed_angular"], result["angular"]
        )

    def test_far_field_has_required_rotation_parity(self):
        result = far_rotation_field()
        reversed_field = result["field"].subs({
            component: -component for component in result["angular"]
        })
        self.assertEqual(sp.simplify(reversed_field + result["field"]),
                         sp.zeros(3, 1))

    def test_far_field_curl_is_dipolar(self):
        result = far_rotation_field()
        self.assertEqual(
            sp.simplify(result["curl"] - result["expected_curl"]),
            sp.zeros(3, 1),
        )

    def test_moving_packet_couples_linearly_to_rotation_field(self):
        result = packet_hamiltonian()
        self.assertEqual(
            result["rotation_lagrangian_coefficient"],
            result["mass"] * result["c"],
        )
        self.assertEqual(
            result["rotation_hamiltonian_coefficient"], -result["c"]
        )

    def test_orbital_torque_has_lense_thirring_sign(self):
        result = orbital_precession()
        self.assertEqual(
            sp.simplify(result["torque"] - result["expected_torque"]),
            sp.zeros(3, 1),
        )

    def test_axis_precession_has_dipole_shape_and_coefficient(self):
        result = axis_precession()
        self.assertEqual(sp.simplify(result["rate"] - result["expected"]),
                         sp.zeros(3, 1))


if __name__ == "__main__":
    unittest.main()
