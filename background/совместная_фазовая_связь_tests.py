import unittest

import sympy as sp

from совместная_фазовая_связь import (
    condensate_kinetic_degeneracy, derive, scalar_rate_phase_sector,
    vacuum_kinetic_mixing,
)


class JointPhaseCouplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = derive()
        cls.symbols = cls.result["symbols"]

    def test_theta_phase_reciprocity_comes_from_same_term(self):
        self.assertEqual(
            self.result["reciprocity"], {"f": 0, "p": 0, "w": 0},
        )

    def test_homogeneous_phase_clock_has_rate_s(self):
        f, p = self.symbols["f"], self.symbols["p"]
        mu = self.symbols["mu"]
        expected = mu**2*(p/f)**2
        self.assertEqual(
            sp.simplify(self.result["frequency_squared"]-expected), 0,
        )

    def test_radial_characteristic_speed_is_c_over_n(self):
        f, p, c = (
            self.symbols["f"], self.symbols["p"], self.symbols["c"],
        )
        expected = c**2*p**2/f**6
        self.assertEqual(
            sp.simplify(self.result["radial_speed_squared"]-expected), 0,
        )

    def test_phase_motion_sources_every_theta_variable(self):
        phi_t = self.symbols["phi_t"]
        for source in self.result["sources"].values():
            self.assertNotEqual(sp.diff(source, phi_t), 0)

    def test_rest_clock_does_not_fix_wave_speed(self):
        result = scalar_rate_phase_sector()
        symbols = result["symbols"]
        s, mu, b = (symbols[name] for name in ("s", "mu", "B"))
        self.assertEqual(result["dispersion_residual"], 0)
        self.assertEqual(result["rest_frequency"], s*mu)
        self.assertNotEqual(sp.diff(result["group_speed"], b), 0)

    def test_uniform_frequency_conflicts_with_external_reference(self):
        result = scalar_rate_phase_sector()
        symbols = result["symbols"]
        s, b = symbols["s"], symbols["B"]
        self.assertEqual(
            sp.simplify(result["uniform_frequency_residual"].subs(b, s**2)),
            0,
        )
        self.assertNotEqual(result["external_uniform_residual"].subs(s, sp.Rational(1, 2)), 0)

    def test_candidate_light_mismatch_and_undetermined_source_weight(self):
        result = scalar_rate_phase_sector()
        s = result["symbols"]["s"]
        mu = result["symbols"]["mu"]
        z = result["symbols"]["Z"]
        self.assertEqual(
            sp.simplify(result["light_speed_difference"]+s*(1-s)**2/4), 0,
        )
        amplitude_norm = sp.Symbol("amplitude_norm", real=True)
        self.assertEqual(
            result["resting_source"], -2*z*s*mu**2*amplitude_norm,
        )

    def test_static_escape_threshold_is_below_light_at_finite_rate(self):
        result = scalar_rate_phase_sector()
        symbols = result["symbols"]
        s, c, b = (symbols[name] for name in ("s", "c", "B"))
        self.assertEqual(
            sp.simplify(result["escape_local_speed_squared"]-c**2*(1-s**2)),
            0,
        )
        self.assertFalse(result["escape_local_speed_squared"].has(b))
        self.assertEqual(
            result["escape_local_speed_squared"].subs(s, sp.Rational(1, 2)),
            3*c**2/4,
        )

    def test_phase_symmetric_mixing_vanishes_in_empty_vacuum(self):
        result = vacuum_kinetic_mixing()
        weights = result["symbols"]
        self.assertEqual(result["mixed_hessian_at_vacuum"], sp.zeros(3))
        self.assertEqual(
            result["kinetic_hessian_at_vacuum"],
            sp.diag(weights["A"], 2*weights["Z"], 2*weights["Z"]),
        )

    def test_nonzero_phase_background_allows_degenerate_joint_kinetics(self):
        result = condensate_kinetic_degeneracy()
        symbols = result["symbols"]
        self.assertEqual(
            result["scalar_determinant"],
            symbols["A"]*symbols["D"]-symbols["B"]**2,
        )
        self.assertEqual(
            result["degenerate_theta_coefficient"],
            symbols["B"]**2/symbols["D"],
        )
        self.assertEqual(
            result["hessian"].subs(
                symbols["A"], result["degenerate_theta_coefficient"]
            ).rank(),
            2,
        )
        self.assertEqual(
            result["rotating_background_energy"],
            2*symbols["Z"]*symbols["rho_0"]**2*symbols["s"]**2*symbols["mu"]**2,
        )


if __name__ == "__main__":
    unittest.main()
