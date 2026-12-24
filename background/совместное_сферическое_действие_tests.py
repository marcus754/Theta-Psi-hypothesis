import unittest

import sympy as sp

from совместное_сферическое_действие import (
    central_coordinates,
    constraint_equations,
    derive,
    kinetic_structure_from_transfer_constraint,
    linear_vacuum_equations,
    normalization_from_conservation,
    operational_coefficients,
    spatial_structure_from_stellar_benchmark,
    static_fluid_limit,
)


class JointSphericalActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = derive()

    def test_theta_velocity_matrix_is_degenerate(self):
        self.assertEqual(self.result["theta_hessian_rank"], 1)
        self.assertEqual(self.result["momenta"]["p"], 0)
        self.assertEqual(self.result["momenta"]["w"], 0)

    def test_static_part_is_known_cross_gradient(self):
        s = self.result["symbols"]
        expected = s["c"]**4/(2*sp.pi*s["G"])*s["f_r"]*s["p_r"]
        self.assertEqual(sp.simplify(self.result["theta_spatial"]-expected), 0)

    def test_psi_sources_both_constraints(self):
        sources = self.result["matter_sources"]
        phi_t = self.result["symbols"]["phi_t"]
        self.assertNotEqual(sp.diff(sources["p"], phi_t), 0)
        self.assertNotEqual(sp.diff(sources["w"], phi_t), 0)

    def test_linear_energy_constraint_is_laplace_equation(self):
        result = linear_vacuum_equations()
        _, _, shift = result["fields"]
        del shift
        u = result["fields"][0]
        radius = result["radius"]
        coefficient = result["spatial_coefficient"]
        expected = -coefficient*radius**2*(
            sp.diff(u, radius, 2)+2*sp.diff(u, radius)/radius
        )
        self.assertEqual(
            sp.simplify(result["energy_constraint"]-expected), 0,
        )

    def test_linear_momentum_constraint_removes_radial_time_mode(self):
        result = linear_vacuum_equations()
        u = result["fields"][0]
        time, radius = result["time"], result["radius"]
        coefficient = result["temporal_coefficient"]
        expected = -4*coefficient*radius**2*sp.diff(u, radius, time)
        self.assertEqual(
            sp.simplify(result["momentum_constraint"]-expected), 0,
        )

    def test_transfer_constraint_selects_cross_kinetic_term(self):
        result = kinetic_structure_from_transfer_constraint()
        symbols = result["symbols"]
        self.assertEqual(result["solution"], [
            {symbols["a"]: 0, symbols["d"]: 0},
        ])
        expected_density = (
            symbols["b"]*symbols["radius"]**2
            *(2*sp.diff(symbols["u"], symbols["time"])
              -symbols["w"]/symbols["radius"])
            *(6*sp.diff(symbols["u"], symbols["time"])
              -symbols["w"]/symbols["radius"]
              -2*sp.diff(symbols["w"], symbols["radius"]))
        )
        self.assertEqual(
            sp.simplify(result["selected_density"]-expected_density), 0,
        )
        self.assertEqual(
            sp.simplify(
                result["selected_shift_equation"]
                -4*symbols["b"]*symbols["radius"]**2
                *sp.diff(symbols["u"], symbols["radius"], symbols["time"])
            ),
            0,
        )

    def test_operational_scales_fix_joint_coefficients(self):
        result = operational_coefficients()
        f, p = result["symbols"]["f"], result["symbols"]["p"]
        self.assertEqual(result["measure"], p*f**5)
        self.assertEqual(result["time_coefficient"], f**7/p)
        self.assertEqual(result["spatial_coefficient"], p*f)
        self.assertEqual(result["mass_coefficient"], p*f**5)

    def test_energy_conservation_fixes_temporal_normalization(self):
        result = normalization_from_conservation()
        symbols = result["symbols"]
        self.assertEqual(
            result["relation"][symbols["C"]],
            symbols["D"]/(4*symbols["c"]**2),
        )
        self.assertEqual(
            result["newtonian_temporal"],
            symbols["c"]**2/(8*sp.pi*symbols["G"]),
        )

    def test_nonlinear_star_removes_spatial_ambiguity(self):
        result = spatial_structure_from_stellar_benchmark()
        symbols = result["symbols"]
        chi_surface = symbols["chi_surface"]
        radius = symbols["surface_radius"]
        expected = (
            144*sp.sqrt(2)*(chi_surface-1)**2
            /(radius**2*(chi_surface+1)**sp.Rational(13, 2))
        )
        self.assertEqual(
            sp.simplify(result["center_laplacian"]-expected), 0,
        )
        self.assertEqual(result["ambiguity_solution"], [0])

    def test_static_variations_give_fluid_energy_and_pressure(self):
        result = static_fluid_limit()
        self.assertEqual(result["p_variation_identity"], 0)
        self.assertEqual(result["f_variation_identity"], 0)

    def test_static_limit_reduces_to_tov(self):
        result = static_fluid_limit()
        symbols = result["symbols"]
        self.assertEqual(
            result["mass_radius_derivative"],
            2*symbols["kappa"]*symbols["r"]**2*symbols["epsilon"],
        )
        self.assertEqual(
            sp.simplify(
                result["first_integral_flow"]
                +(1+2*symbols["q"]+symbols["y"])
                *result["first_integral"]
            ),
            0,
        )
        self.assertEqual(result["lapse_gradient_residual"], 0)

    def test_positive_rate_coordinate_preserves_finite_constraint(self):
        result = central_coordinates()
        self.assertEqual(result["variation_identity"], 0)
        self.assertEqual(result["phase_frequency_squared"],
                         result["mu"]**2*sp.exp(-2*result["chi"]))

    def test_two_rate_boundaries_are_symmetric_coordinates(self):
        result = central_coordinates()
        self.assertEqual(result["reflection_identity"], 0)
        self.assertEqual(result["inverse_rate_identity"], 1)

    def test_full_constraints_follow_from_joint_action(self):
        result = constraint_equations()
        self.assertEqual(result["energy_variation_residual"], 0)
        self.assertEqual(result["momentum_variation_residual"], 0)


if __name__ == "__main__":
    unittest.main()
