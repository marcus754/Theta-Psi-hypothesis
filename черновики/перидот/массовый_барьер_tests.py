import math
import unittest
import sympy as s
from массовый_барьер import Law,symbolic,scan


class TestBarrier(unittest.TestCase):
    def test_variation(self):
        r=symbolic()
        self.assertTrue(r["variation_exact"], r)
        self.assertTrue(r["static_lapse_identity"])

    def test_weak(self):
        x,e=s.symbols("x e",positive=True)
        h=2*x-x*x+e*(1-x)**2/x
        f=s.Rational(2,3)-x*x+x**3/3+e*(-s.log(x)-s.Rational(3,2)+2*x-x*x/2)
        self.assertEqual(s.simplify(s.diff(f,x)+h),0)
        self.assertEqual(f.subs(x,1),0)
        self.assertEqual(h.subs(x,1),1)
        self.assertEqual(s.diff(h,x).subs(x,1),0)

    def test_inverse_and_bound(self):
        for e in (.1,.01,.001,1e-5):
            law=Law(e)
            for x in (1,.999,.9,.6,.1,.001,1e-8):
                ratio=law.mass(x)
                self.assertAlmostEqual(law.inverse(ratio),x,places=10)
                self.assertGreaterEqual(law.speed(ratio),e/8)
            self.assertGreater(law.mass_log(1e7),100*e)

    def test_redshift_minimum(self):
        for e in (.1,.01,.001,1e-5):
            law=Law(e)
            m=law.minimum()
            x=m["X"]
            self.assertLess(m["lapse"],math.sqrt(x*1.01)*law.h(x*1.01))
            self.assertLess(m["lapse"],math.sqrt(x*.99)*law.h(x*.99))
        self.assertGreater(Law(1e-6).minimum()["redshift"],1000)

    def test_regular_initial_slice(self):
        for e in (.5,.01,1e-6):
            a=Law(e).regular_initial_slice()
            self.assertEqual(a["flat_radius"],2)
            self.assertGreater(a["min_X"],0)
            self.assertGreater(a["min_induced_rr"],0)

    def test_radiation_control(self):
        law=Law(1e-6)
        r=law.radiation_control()
        self.assertGreater(r["local_heat_over_rest"],1000)
        self.assertGreater(r["available_heat_at_infinity"],.99)
        self.assertLess(r["first_pulse_energy_over_rest"],1e-6)
        self.assertGreater(r["photon_radius"],law.minimum()["r_over_mass"])

    def test_rays(self):
        for row in Law(.001).trace():
            self.assertLess(row["arrival"],row["upper_bound"])
            self.assertGreaterEqual(row["min_sampled_speed"],.001/8)


if __name__=="__main__":
    unittest.main()
