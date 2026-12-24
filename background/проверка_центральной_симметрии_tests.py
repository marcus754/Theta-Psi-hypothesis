"""Проверки центральной симметрии наблюдаемого хода."""

import unittest

import sympy as sp

from проверка_центральной_симметрии import (
    constrained_tensor_seed,
    exterior_relation_inside_matter,
    finite_state_boundaries,
    phase_rate_factorization,
    spherical_central_action_candidate,
    tensor_trace_family,
    tensor_external_deviation,
    unlocked_tensor_vacuum_mode,
    split_tensor_link_condition,
)


class CentralSymmetryTests(unittest.TestCase):
    def test_vacuum_spatial_relation_forces_unphysical_stellar_pressure(self):
        result = exterior_relation_inside_matter()
        s = result["symbols"]["s"]
        energy = result["symbols"]["epsilon"]
        self.assertEqual(
            sp.simplify(result["required_pressure"]-energy*(1-s)/(6*s)), 0,
        )
        self.assertEqual(
            sp.simplify(result["surface_source"]-energy*(s-1)/(s+1)), 0,
        )

    def test_second_tensor_component_recovers_external_light_speed(self):
        result = tensor_external_deviation()
        u = result["symbols"]["u"]
        self.assertEqual(result["deviation_identity"], 0)
        self.assertEqual(result["light_residual"], 0)
        self.assertEqual(
            result["weak_deviation"].removeO().coeff(u, 2),
            -sp.Rational(1, 4),
        )
        self.assertEqual(result["weak_source_ratio"], sp.Rational(1, 2))

    def test_unlocked_tensor_keeps_a_vacuum_spherical_wave(self):
        result = unlocked_tensor_vacuum_mode()
        kappa = result["symbols"]["kappa"]
        link = result["symbols"]["C_0"]
        self.assertEqual(result["boundary_residual"], 0)
        self.assertEqual(result["temporal_coefficient"], link+6*kappa)
        self.assertEqual(result["spatial_coefficient"], link+sp.Rational(13, 2)*kappa)
        self.assertEqual(
            result["speed_ratio_squared"],
            (link+sp.Rational(13, 2)*kappa)/(link+6*kappa),
        )

    def test_distinct_temporal_link_can_remove_residual_wave(self):
        result = split_tensor_link_condition()
        kappa = result["symbols"]["kappa"]
        self.assertEqual(result["zero_time_link"], -6*kappa)
        self.assertEqual(result["zero_time_residual"], 0)

    def test_local_dispersion_is_special_relativistic(self):
        result = phase_rate_factorization()
        self.assertEqual(result["dispersion_residual"], 0)

    def test_kinetic_factor_follows_from_dispersion(self):
        result = phase_rate_factorization()
        self.assertEqual(result["kinetic_identity"], 0)

    def test_observed_phase_rate_factorizes(self):
        result = phase_rate_factorization()
        self.assertEqual(result["ray_phase_identity"], 0)
        self.assertEqual(result["phase_rate_identity"], 0)

    def test_two_boundaries_stop_the_same_phase(self):
        result = finite_state_boundaries()
        self.assertEqual(result["field_boundary"], 0)
        self.assertEqual(result["kinetic_boundary"], 0)
        self.assertEqual(result["exchange_residual"], 0)

    def test_single_trace_invariant_cannot_both_decouple_and_constrain_central_mode(self):
        result = tensor_trace_family()
        symbols = result["symbols"]
        self.assertEqual(result["decoupled_weight"], sp.Rational(1, 2))
        self.assertEqual(result["nonpropagating_weight"], 1)
        self.assertEqual(
            result["temporal_hessian_determinant"],
            -36*symbols["kappa"]**2,
        )
        self.assertEqual(
            result["central"].subs(symbols["lambda"], sp.Rational(1, 2)),
            2*symbols["kappa"]*symbols["du"]**2,
        )

    def test_distinct_temporal_and_spatial_weights_give_linear_constraints(self):
        result = constrained_tensor_seed()
        symbols = result["symbols"]
        self.assertEqual(
            result["constrained_temporal"],
            2*symbols["kappa"]*symbols["u_t"]*symbols["div_b"],
        )
        self.assertEqual(
            result["shift_equation"],
            2*symbols["kappa"]*symbols["u_t"],
        )
        gravitation = sp.Symbol("G")
        self.assertEqual(
            result["newton_coefficient"],
            symbols["c"]**2/(16*sp.pi*gravitation),
        )
        expected_laplacian = -4*sp.pi*gravitation*symbols["rho_m"]/symbols["c"]**2
        self.assertEqual(
            sp.solve(
                result["static_equation"].subs(
                    symbols["kappa"], result["newton_coefficient"]
                ),
                symbols["laplace_u"],
            )[0],
            expected_laplacian,
        )

    def test_central_spherical_candidate_has_exponential_static_vacuum(self):
        result = spherical_central_action_candidate()
        symbols = result["symbols"]
        radius, u, kappa, c = (
            symbols[name] for name in ("r", "u", "kappa", "c")
        )
        a = sp.Symbol("a", positive=True)
        self.assertEqual(
            result["time_invariant"].subs({symbols["b"]: 0, symbols["b_r"]: 0}),
            0,
        )
        self.assertEqual(
            sp.simplify(
                result["static_equation"].subs(
                    {sp.Function("u")(radius): a/radius}
                )
            ),
            0,
        )
        self.assertEqual(result["spatial_shell"], -2*kappa*c**2*radius**2*symbols["u_r"]**2)
        self.assertEqual(result["u_time_hessian"], 0)
        self.assertEqual(result["radial_light_speed"], c*sp.exp(-2*u))
        self.assertEqual(result["reciprocity"], {"u": 0, "b": 0})
        self.assertEqual(
            result["weak_bending"],
            4*result["bending_symbols"]["a"]/result["bending_symbols"]["R_perp"],
        )
        matter_flux = (
            symbols["rho_r"]*symbols["rho_t"]
            +symbols["rho"]**2*symbols["phi_r"]*symbols["phi_t"]
        )
        expected_constraint = -radius**2*sp.exp(4*u)*(
            2*kappa*(result["u_tr"]+4*symbols["u_r"]*symbols["u_t"])
            +matter_flux
        )
        self.assertEqual(sp.simplify(result["zero_shift_constraint"]-expected_constraint), 0)
        x = sp.Symbol("x", real=True)
        self.assertEqual(
            result["clock_reference_difference"].removeO().coeff(x, 3),
            sp.Rational(1, 12),
        )
        self.assertEqual(
            result["light_reference_difference"].removeO().coeff(x, 2),
            -sp.Rational(1, 4),
        )


if __name__ == "__main__":
    unittest.main()
