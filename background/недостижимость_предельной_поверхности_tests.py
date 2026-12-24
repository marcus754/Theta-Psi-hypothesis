"""Проверки причинной недостижимости предельной поверхности."""

import unittest

import sympy as sp

from недостижимость_предельной_поверхности import (
    causal_gap_lower_bound,
    missing_directional_benchmark,
    nonlinear_vacuum_mass_result,
    symbolic_result,
)


class BoundaryInaccessibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = symbolic_result()

    def test_signal_speed_follows_phase_clock_and_refraction(self):
        result = self.result
        symbols = result["symbols"]
        expected = (
            symbols["c"]*symbols["R"]**2
            *(symbols["R"]-symbols["a"])
            /(symbols["R"]+symbols["a"])**3
        )
        self.assertEqual(sp.simplify(result["signal_speed"]-expected), 0)

    def test_boundary_is_exponential_not_finite_time(self):
        result = self.result
        symbols = result["symbols"]
        self.assertEqual(
            result["boundary_coefficient"],
            symbols["c"]/(8*symbols["a"]),
        )
        self.assertEqual(result["chi_boundary"], sp.oo)

    def test_global_causal_bound_is_positive(self):
        result = self.result
        symbols = result["symbols"]
        self.assertEqual(
            result["global_critical_radius"], [2*symbols["a"]],
        )
        self.assertEqual(
            result["global_coefficient"],
            4*symbols["c"]/(27*symbols["a"]),
        )
        self.assertGreater(causal_gap_lower_bound(1.0, 10.0, 2.0, 3.0), 0.0)

    def test_signal_time_has_logarithmic_divergence(self):
        self.assertEqual(self.result["primitive_residual"], 0)


class NonlinearVacuumMassTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = nonlinear_vacuum_mass_result()

    def test_constraints_make_mass_radially_constant(self):
        self.assertEqual(self.result["mass_identity"], 0)

    def test_zero_transfer_freezes_spatial_mass_profile(self):
        result = self.result
        symbols = result["symbols"]
        expected = -4*symbols["R"]**2*symbols["f"]**6*sp.diff(
            sp.diff(symbols["f"], symbols["t"])/symbols["p"],
            symbols["R"],
        )
        self.assertEqual(
            sp.simplify(result["zero_transfer_constraint"]-expected),
            0,
        )

    def test_static_vacuum_leaves_two_harmonic_charges(self):
        result = self.result
        symbols = result["symbols"]
        radius = symbols["R"]
        for field, equation_name in (
            (symbols["f"], "static_f_equation"),
            (symbols["p"], "static_p_equation"),
        ):
            laplacian = sp.diff(field, radius, 2)+2*sp.diff(
                field, radius,
            )/radius
            self.assertEqual(
                sp.simplify(result[equation_name]/(-4*radius**2)-laplacian),
                0,
            )

    def test_time_dependent_clock_charge_remains_vacuum_solution(self):
        result = self.result
        symbols = result["symbols"]
        radius, time = symbols["R"], symbols["t"]
        mass_charge = sp.Symbol("a", positive=True)
        clock_charge = sp.Function("b")(time)
        profiles = {
            symbols["f"]: 1+mass_charge/radius,
            symbols["p"]: 1+clock_charge/radius,
        }
        for equation_name in (
            "zero_transfer_constraint",
            "static_f_equation",
            "static_p_equation",
        ):
            self.assertEqual(
                sp.simplify(result[equation_name].subs(profiles).doit()),
                0,
            )

    def test_directional_benchmark_excludes_extra_vacuum_branch(self):
        result = missing_directional_benchmark()
        symbols = result["symbols"]
        expected = (
            (symbols["a"]+symbols["b"])
            /(symbols["R"]*(symbols["R"]+symbols["a"])
              *(symbols["R"]+symbols["b"]))
        )
        self.assertEqual(
            sp.simplify(result["tangential_residual"]-expected),
            0,
        )
        self.assertEqual(
            sp.simplify(result["radial_residual"]+2*expected),
            0,
        )
        self.assertEqual(result["trace_residual"], 0)
        self.assertEqual(result["physical_branch"], 0)


if __name__ == "__main__":
    unittest.main()
