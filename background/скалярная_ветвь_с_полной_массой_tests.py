"""Проверки решений, массы, выхода света и зависимости от границы."""

import unittest

from background.скалярная_ветвь_с_полной_массой import solve_bound_state


class MassConsistentScalarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = solve_bound_state(.1, tolerance=1e-10)
        cls.report = cls.state.report()

    def test_integral_energy_matches_independent_far_charge(self):
        self.assertLess(abs(self.report["relative_mass_gap"]), 1e-8)

    def test_solution_is_nonzero_localized_regular_and_bound(self):
        r = self.report
        self.assertGreater(r["charge"], 0)
        self.assertGreater(r["minimum_root_rate"], 0)
        self.assertLess(r["central_rate"], 1)
        self.assertGreater(r["frequency"], 0)
        self.assertLess(r["frequency"], 1)
        self.assertLess(r["relative_matter_boundary_amplitude"], 1e-10)
        self.assertGreater(r["minimum_relative_amplitude"], -1e-8)
        self.assertLess(r["maximum_boundary_residual"], 1e-9)
        self.assertLess(r["maximum_equation_residual"], 2e-10)

    def test_light_crosses_interior_in_finite_time(self):
        r = self.report
        self.assertGreater(
            r["light_time_to_charge_radius_90"], r["charge_radius_90"]
        )
        self.assertLess(
            r["light_time_to_charge_radius_90"],
            r["charge_radius_90"]/r["central_rate"]*1.001,
        )

    def test_solution_converges_when_outer_boundary_is_moved(self):
        other = solve_bound_state(.1, outer_radius=80., tolerance=1e-10).report()
        for key in ("frequency", "central_rate", "energy", "charge"):
            relative = abs(other[key]-self.report[key])/abs(self.report[key])
            self.assertLess(relative, 1e-7, key)

    def test_continuation_reaches_stronger_field(self):
        previous = self.state
        for amplitude in (.2, .4, .65, .8, 1., 1.3, 1.7, 2.2):
            previous = solve_bound_state(amplitude, previous=previous)
        report = previous.report()
        self.assertLess(report["central_rate"], .07)
        self.assertGreater(report["central_rate"], .05)
        self.assertLess(abs(report["relative_mass_gap"]), 1e-7)
        self.assertLess(report["relative_matter_boundary_amplitude"], 1e-10)


if __name__ == "__main__":
    unittest.main()
