import unittest
import numpy as np
import sympy as s

from глобальные_связи import Law,GeneralLaw,Initial,evolution_law
from вакуумный_отклик import K,A
from динамический_отклик import Evolution,diff,radial_divergence


class GlobalTests(unittest.TestCase):
    def test_regular_initial_data_and_exact_exterior(self):
        ini=Initial(Law(),scale=12)
        ans=ini.check()
        self.assertEqual(ans["status"],"GLOBAL_INITIAL_DATA")
        self.assertTrue(ans["initial_untrapped"])
        self.assertGreater(ans["speed_at_r055"],2)
        self.assertGreater(ans["inward_flux_at_r055"],1)
        self.assertLess(ans["momentum_residual"],1e-6)
        self.assertLess(ans["hamiltonian_residual"],1e-6)
        for r in (1.01,2.,20.,1000.):
            y=ini.at(r)
            causal=y["mu"]/r+(r*y["kt"])**2
            self.assertAlmostEqual(r*causal,ans["mass_radius"],places=12)
            self.assertAlmostEqual(y["N"],1.)
        for r in (.01,.005):
            y=ini.at(r)
            self.assertLess(abs(y["mu"]/r**3),100)
            self.assertLess(abs(y["kt"]/r**2),1000)

    def test_general_mixed_variation_initial(self):
        x=Initial(GeneralLaw(-K**4+A**4+K*K*A*A),scale=1).check()
        self.assertEqual(x["status"],"GLOBAL_INITIAL_DATA")
        self.assertGreater(x["speed_at_r055"],1)
        self.assertIsNone(evolution_law(-K**4+A**4+K*K*A*A))
        self.assertEqual(evolution_law(-K**4+A**6).q,6)

    def test_variational_identities(self):
        r=s.symbols("r",positive=True)
        lam,N,b,X,lt,xt=[s.Function(v)(r) for v in ("l","N","b","X","lt","xt")]
        L=s.exp(lam)
        kr=(lt-b*s.diff(lam,r)-s.diff(b,r))/N
        kt=-b/(N*r);k=kr+2*kt;a=s.diff(N,r)/(N*L)
        Pi=(xt-b*s.diff(X,r))/N
        P=-k**4+a**4;pk=-4*k**3;pa=4*a**3
        kinetic=-4*k*kt+6*kt**2
        vol=N*r*r*L
        I=2*N*(L+1/L)+4*r*s.diff(N,r)/L+vol*(kinetic+P+(Pi**2-s.diff(X,r)**2/L**2)/2)
        pp=r*r*L*(-4*kt+pk)
        mom=s.diff(pp,r)-(s.diff(lam,r)+2/r)*pp+r*L*(4*k-12*kt)-r*r*L*Pi*s.diff(X,r)
        lapse=(2*(1-L**-2)/r**2+4*s.diff(lam,r)*L**-2/r-kinetic+P-k*pk-a*pa
               -(Pi**2+s.diff(X,r)**2/L**2)/2-s.diff(r*r*pa,r)/(r*r*L))*r*r*L
        lam_eq=2*N*(L-1/L)-4*r*s.diff(N,r)/L+vol*(kinetic+P-a*pa+
                   (Pi**2+s.diff(X,r)**2/L**2)/2)+s.diff(b*pp,r)
        for var,result in [(b,mom),(N,lapse),(lam,lam_eq)]:
            eq=s.diff(I,var)-s.diff(s.diff(I,s.diff(var,r)),r)
            # Substitute independent polynomial functions then compare exact
            # rational value; avoids huge simplification of generic jets.
            vals={lam:r**2/20,N:1+r*r/10,b:r/20,X:1-r*r/5,lt:r*r/7,xt:r/11}
            expr=(eq-result).subs(vals,simultaneous=True).doit().subs(r,s.Rational(2,3))
            self.assertLess(abs(float(expr.evalf())),1e-12)

    def test_finite_volume_center(self):
        dr=.01;r=(np.arange(100)+.5)*dr
        q=np.stack([r*r,2*r*r])
        div=radial_divergence(q,np.ones_like(r),np.ones_like(r),dr)
        np.testing.assert_allclose(div[0,:-1],6.,atol=1e-10)
        np.testing.assert_allclose(diff(r**3,dr,-1)[:-2],3*r[:-2]**2,atol=1e-10)

    def test_short_evolution_and_boundary_mass(self):
        result=Evolution(Law(),96,scale=1.).run(.0005)
        self.assertEqual(result["status"],"FINITE_INTERVAL")
        self.assertLess(result["final"]["hamiltonian_residual"],1e-4)
        self.assertLess(result["final"]["momentum_residual"],1e-9)
        self.assertLess(result["final"]["half_energy_radius"],result["initial"]["half_energy_radius"])
        self.assertLess(abs(result["final"]["mass_tail_estimate"]-result["initial"]["mass_tail_estimate"]),1e-6)


if __name__=="__main__":
    unittest.main()
