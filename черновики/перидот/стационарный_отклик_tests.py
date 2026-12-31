import unittest

import numpy as np
import sympy as s

from вакуумный_отклик import K,A
from стационарный_отклик import Stationary,verify


class StationaryTests(unittest.TestCase):
    def test_full_variation_against_direct_symbolic(self):
        rr,N,B,R,u,v,w,L=s.symbols("r N B R u v w L",real=True)
        variables=(rr,N,B,R,u,v,w,L)
        E=s.sqrt(N*N+B*B)
        k=(v+2*B/rr)/(N*L)
        a=(N*u+B*v)/(E*N*L)
        p=-k**4+a**4
        I=2*N*(L+1/L)+4*rr*u/L+N*L*rr**2*(
            p+((s.Rational(15,100)**2/N**2-s.Rational(2,10)**2)*R**2-w*w/L**2)/2)
        g=s.Matrix([s.diff(I,x) for x in variables])
        h=g.jacobian(variables)
        args=(s.Rational(5),s.Rational(4,5),s.Rational(-3,5),
              s.Rational(1,100),s.Rational(1,10),s.Rational(1,5),
              s.Rational(1,1000),s.Rational(3,2))
        sub=dict(zip(variables,args))
        y=np.array([float(x) for x in args[1:]])
        val,grad,hess,_,_=Stationary(-K**4+A**4).variational(5.,y)
        self.assertAlmostEqual(val,float(I.subs(sub)),places=10)
        np.testing.assert_allclose(grad,np.array(g.subs(sub),float).ravel(),atol=1e-10)
        np.testing.assert_allclose(hess,np.array(h.subs(sub),float),atol=1e-10)

    def test_constraint_roots(self):
        model=Stationary(-K**4+A**4)
        for r in (2.,5.,10.):
            for R in (0.,.01,.05):
                y=model.initial(r,.8,-.3,.01,.005,R,R/10)
                _,g,_,k,a=model.variational(r,y)
                self.assertLess(abs(g[7]),1e-10)
                self.assertAlmostEqual(k,.01)
                self.assertAlmostEqual(a,.005)

    def test_schwarzschild_vacuum_control(self):
        # P=0, N=sqrt(1-1/r), L=1/N, arbitrary orientation B.
        model=Stationary(s.Integer(0))
        for r in (1.2,2.,5.,10.):
            N=np.sqrt(1-1/r); u=1/(2*r*r*N)
            upp=-1/(r**3*N)-1/(4*r**4*N**3)
            y=np.array([N,-.2,0.,u,.1,0.,1/N])
            yp=np.array([u,.1,0.,upp,0.,0.,-u/(N*N)])
            _,g,h,_,_=model.variational(r,y)
            self.assertLess(abs(g[7]),1e-10)
            np.testing.assert_allclose(h[4:7,0]+h[4:7,1:]@yp,g[1:4],atol=1e-10)

    def test_superluminal_on_shell(self):
        rows=verify(-K**4+A**4)["solutions"]
        self.assertEqual(len(rows),2)
        for row in rows:
            self.assertEqual(row["status"],"LOCAL_SOLUTION")
            self.assertLess(row["equations_residual"],1e-6)
            self.assertLess(row["constraint_residual"],1e-9)
            self.assertTrue(row["center_characteristics"]["positive_energy"])
            self.assertTrue(row["center_characteristics"]["superluminal"])
            self.assertAlmostEqual(row["center_characteristics"]["speeds"][1],1.9990256,places=5)
            self.assertEqual(row["global_regular_collapse"],"NOT_TESTED")

    def test_luminal_on_shell_control(self):
        for row in verify(-K**2+A**2/3)["solutions"]:
            self.assertEqual(row["status"],"LOCAL_SOLUTION")
            c=row["center_characteristics"]
            np.testing.assert_allclose(c["speeds"],[-1.,1.],atol=1e-9)
            self.assertFalse(c["superluminal"])

    def test_degenerate_not_called_solution(self):
        self.assertEqual(verify(K**4)["status"],"DEGENERATE_UNRESOLVED")


if __name__=="__main__":
    unittest.main()
