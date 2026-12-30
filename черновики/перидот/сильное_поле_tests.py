"""Проверки нелинейного уровня на известных и отрицательных примерах."""
import unittest

import sympy as s

from проверятор import controls, evaluate, make_double, R
from сильное_поле import (constraints_at_node, nonlinear_stage, core_data,
                          ray_vacuum, solve_packet, evolve_reference, vacuum_variation)


class NonlinearChecks(unittest.TestCase):
    def test_independent_weak_tests(self):
        for p, q in ((1,0),(0,0),(0,1),(2,5)):
            c=make_double(1, er=R**(2*p+1)/10, ek=R**(2*q+2)/20)
            row=constraints_at_node(c)
            if p>=q:
                self.assertEqual(row["W"],"FAIL")
            else:
                self.assertEqual(row["C"],"FAIL")
                self.assertEqual(row["acceleration_pole_residue"],4)
        self.assertEqual(constraints_at_node(make_double(1))["C"],"NO_DIRECTION_OBSTRUCTION")

    def test_finite_source_constraints_and_expansions(self):
        for a in (1e-8,.4,1.2,2.,5.):
            row=core_data(a,1.,1.)
            self.assertLess(row["hamiltonian_relative_residual"],1e-9)
            self.assertEqual(row["initial_trapped"],a>1)
            self.assertEqual(row["theta_out"]<0,a>1)
            self.assertLess(row["theta_in"],0)

    def test_nonlinear_counterexample_with_variable_F(self):
        for F in (s.S.One,1+R**2/10):
            p=make_double(F)
            row=nonlinear_stage(p,evaluate("control",p))
            self.assertEqual(row["status"],"TRAPPED_INITIAL_DATA")
            self.assertTrue(row["nonlinear_mass_witness"])
            for ring,sign in (("inside",-1),("outside",1)):
                found=row["packets"][ring]
                self.assertGreater(sign*found["delta_M"],0)
                self.assertLess(found["refinement_difference"],1e-8)
                self.assertLess(found["hamiltonian_relative_residual"],1e-7)
                self.assertLess(found["mass_integral_residual"],1e-8)
            self.assertEqual(row["global_escape"],"NOT_PROVED")

    def test_automatic_frequency_selection(self):
        p=make_double(1)
        p["U"]=1000*R**2
        row=solve_packet(1.25,1.65,2.,p,-1)
        self.assertEqual(row["status"],"WITNESS",row)
        self.assertGreater(row["waves"],1)
        self.assertLess(row["delta_M"],0)

    def test_vacuum_rays(self):
        rows=ray_vacuum()["rows"]
        self.assertTrue(all(r["reached"] for r in rows))
        self.assertGreater(rows[1]["time"],rows[0]["time"])
        self.assertLess(rows[0]["delay_residual"],1e-6)
        self.assertLess(rows[1]["delay_residual"],1e-5)
        self.assertEqual(rows[-1]["direction"],"inward")

    def test_independent_vacuum_variation(self):
        p=make_double(1)
        row=vacuum_variation(p)
        self.assertEqual(row["status"],"EXACT_TRAPPING_PROFILE")
        self.assertTrue(all(x["radial_identity"] for x in row["profiles"].values()))
        p=dict(controls())["regular_common_cone"]
        row=vacuum_variation(p)
        self.assertEqual(row["status"],"UNRESOLVED")
        self.assertTrue(all(not x["radial_identity"] for x in row["profiles"].values()))

    def test_no_false_pass_on_unsupported_branch(self):
        p=dict(controls())["regular_common_cone"]
        row=nonlinear_stage(p,evaluate("regular",p))
        self.assertEqual(row["status"],"UNRESOLVED_REGULAR_BRANCH")

    def test_coupled_ray_smoke(self):
        row=evolve_reference(64,.01,end=.08)
        self.assertTrue(row["completed"],row)
        self.assertTrue(all(d>0 for d in row["ray_displacement"]))
        self.assertLess(row["mass_error"],1e-3)
        self.assertIsNone(row["arrival_times"][0])


if __name__=="__main__":
    unittest.main()
