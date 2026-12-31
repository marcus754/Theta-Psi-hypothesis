import unittest
import sympy as s
import numpy as np
from согласованный_тензор import Candidate,symbolic,scan


class TestJointTensor(unittest.TestCase):
    def test_symbolic(self):
        r=symbolic()
        self.assertTrue(r["common_cone"])
        self.assertTrue(r["bracket_ibp"])

    def test_weak_order(self):
        # t=P+R+O((P+R)^3); R линейна, P квадратичен в возмущении.
        t,P,R,p,e=s.symbols("t P R p e")
        a=1+t**2
        H=a*P-R/a-s.Rational(2,3)*t**3+p**4
        weak=s.series(H.subs({t:e, P:e**2*P,R:e*R,p:e*p}),e,0,3).removeO()
        self.assertEqual(s.expand(weak-(e**2*P-e*R)),0)

    def test_controls(self):
        r=Candidate(.1,2,.1,4).evaluate()
        self.assertTrue(all(x>0 for x in r["pg_residual"]))
        self.assertTrue(all(x>0 for x in r["maximal_residual"]))

    def test_local_constraints(self):
        r=Candidate(.1,2,.01,4).patch()
        self.assertLess(max(r["primary_and_secondary_max_residual"]),1e-6)
        self.assertLess(r["tolerance_difference"],1e-6)
        self.assertGreater(r["min_spatial_inverse_metric"],0)
        self.assertGreater(r["min_causal_compactness"],1)

    def test_exterior(self):
        r=Candidate(.1,2,.1,4).exterior()
        self.assertLess(r["mass_estimate_difference"],1e-6)
        self.assertLess(r["trace_inner_difference"],1e-6)
        run=r["runs"][-1]
        self.assertGreater(run["inner_compactness"],1)
        self.assertGreater(run["outer_radius"],50)
        self.assertGreater(run["min_spatial_inverse_metric"],0)
        self.assertLess(run["max_constraint_residual"],1e-6)

    def test_secondary_not_automatic(self):
        c=Candidate(.1,2,.01,4)
        q,p=.8,.3
        t,a,da,R,C,Cp,tq,tp=c.vacuum_state(q,p)
        dq=p-3*q
        # Первичные связи допускают постоянный p; вторичное условие — нет.
        self.assertGreater(abs((2*q*a-C)*da*tq*dq),1e-3)


if __name__=="__main__":
    unittest.main()
