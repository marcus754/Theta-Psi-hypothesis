import unittest
import sympy as s
from вакуумный_отклик import K,A,F,principal,diagnose,scan,zero,phase_reference,from_terms


class VacuumResponseTests(unittest.TestCase):
    def test_independent_variation(self):
        x,y,k,a,z,w,b,c,d=s.symbols("x y k a z w b c d")
        # Direct expansion of K_ij K^ij-K² and spatial curvature,
        # then independent auxiliary variation.
        L=F*((z-x)**2+2*z*z-(3*z-x)**2+2*w*w+4*y*w)
        L+=(b*(3*z-x)**2+2*c*(3*z-x)*y+d*y*y)/2
        v=s.solve([s.diff(L,x),s.diff(L,y)],(x,y))
        reduced=s.cancel(L.subs(v,simultaneous=True))
        _,_,q=principal((b*K*K+2*c*K*A+d*A*A)/2)
        self.assertTrue(zero(reduced-q[0]*z*z-2*q[1]*z*w-q[2]*w*w))

    def test_known_constant_control(self):
        # lambda=1-b/(2F), alpha=d/(2F):
        # c_s²=(lambda-1)/(3lambda-1)*(2-alpha)/alpha.
        lam,alpha=s.symbols("lambda alpha")
        _,_,(c,d,g)=principal(F*((1-lam)*K*K+alpha*A*A))
        self.assertTrue(zero(d))
        self.assertTrue(zero(-g/c-(lam-1)/(3*lam-1)*(2-alpha)/alpha))

    def test_exact_luminal_not_weak(self):
        # b=-2,d=? 1/b+1/d=1 => d=2/3.
        v=diagnose(-K*K+A*A/3)
        self.assertTrue(v["common_radial_cone_identity"])
        self.assertFalse(v["weak_quadratic_unchanged"])
        self.assertTrue(v["witnesses"][0]["positive_energy"])

    def test_rank(self):
        for p in (K**4,A**4,K**6):
            self.assertEqual(diagnose(p)["status"],"RANK_DEFICIENT_REQUIRES_CONSTRAINT_CHECK")
        self.assertTrue(diagnose(K**2*A**2)["PG_direction_unaltered"])
        self.assertTrue(diagnose(K**2*A**2)["maximal_direction_unaltered"])

    def test_both_responses(self):
        for p in (K**4+A**4,-K**4+A**4,(K**2+A**2)**2):
            v=diagnose(p)
            self.assertTrue(v["weak_quadratic_unchanged"])
            self.assertFalse(v["PG_direction_unaltered"])
            self.assertFalse(v["maximal_direction_unaltered"])
            self.assertFalse(v["common_radial_cone_identity"])

    def test_radial_variation_at_controls(self):
        r,M,C=s.symbols("r M C",positive=True)
        pg=-3*s.sqrt(M/r**3)/2
        E=s.sqrt(1-M/r+C**2/r**4)
        ar=s.diff(E,r)
        self.assertFalse(zero(s.diff((4*K**3).subs(K,pg),r)))
        self.assertNotEqual(s.diff(4*r*r*ar**3,r).subs({M:1,C:1,r:2}),0)

    def test_phase_reference(self):
        v=phase_reference()
        self.assertTrue(v["aligned_first_variations_zero"])
        self.assertEqual(v["aligned_fixed_direction_kinetic"],"p")
        self.assertEqual(v["aligned_fixed_direction_gradient"],"q")
        # PG metric in (T,r), inverse g^TT=-1, g^Tr=V.
        V,w=s.symbols("V w",positive=True)
        ginv=s.Matrix([[-1,V],[V,1-V*V]])
        grad=s.Matrix([w,0])
        m=s.Matrix([1,-V])
        self.assertEqual((grad.T*ginv*grad)[0],-w*w)
        self.assertEqual((m.T*grad)[0],w)
        self.assertEqual((grad.T*(ginv+m*m.T)*grad)[0],0)
        self.assertEqual((ginv*grad+w*m),s.zeros(2,1))

    def test_input(self):
        self.assertEqual(from_terms({"name":"x","terms":[[4,0,"-1"],[0,4,"1"]]})["status"],
                         "RADIAL_SCALAR_NOT_COMMON")
        with self.assertRaises(ValueError):
            from_terms({"name":"bad","terms":[[0,1,"1"]]})

    def test_scan(self):
        rows=scan()
        self.assertEqual(len(rows),15)
        self.assertEqual(len({x["name"] for x in rows}),15)


if __name__=="__main__":
    unittest.main()
