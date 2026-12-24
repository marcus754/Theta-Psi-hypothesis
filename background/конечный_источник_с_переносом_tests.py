"""Проверки регулярного конечного источника и вакуумной причинной границы."""

import unittest
from functools import lru_cache
import numpy as np
import sympy as s
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from .вакуум_с_переносом_тетта import solve_vacuum,vacuum_operator,vacuum_clock_and_residual,coefficients
from .конечный_источник_с_переносом import build_source,evaluate_source,vacuum_fields,shell_profile
from . import сферическая_энергетика_тетта as canonical


@lru_cache(None)
def angular_variation():
    r,a,l,v,j,e=(*vacuum_operator()['variables'][:2],s.symbols('l'),
                 *vacuum_operator()['variables'][2:])
    ap,lp,jp,R,Rp=s.symbols('ap lp jp R Rp'); L=s.exp(l)
    C=-2*e/(1-2*e)
    f=2*L+2*Rp*Rp/L+4*R*Rp*a/L
    f+=(-4*R*Rp*v*(a*v+j)-2*v*v*Rp*Rp
        +C*R*R*(a*v+j+2*v*Rp/R)**2/2+e*R*R*a*a)/L
    left=s.diff(f,R).subs({R:r,Rp:1})
    flux=s.diff(f,Rp).subs({R:r,Rp:1})
    derivative=s.diff(flux,r)+s.diff(flux,a)*ap+s.diff(flux,l)*lp
    derivative+=s.diff(flux,v)*j+s.diff(flux,j)*jp
    return s.lambdify((r,a,l,v,j,e,ap,lp,jp),left-derivative-a*flux,'numpy',cse=True)


@lru_cache(None)
def independent_canonical():
    x=canonical.spherical_lagrangian(); f=x['coeff']
    r,L,xp,z,zp,k1,k2,a,omega,e,xi=s.symbols('r L xp z zp k1 k2 a omega eps xi')
    F=1+xi*z*z/2; h=xi*z
    values={f[k]:0 for k in ('Ct','Cs','dk','er','ek','ell','nu')}
    values.update({f['F']:F,f['Fz']:h,f['ca']:2*e*F,f['cs']:4*F,
        f['ct']:-8*F/3-2*e*F/(1-2*e),
        f['dr']:-2*h*(3*e-2)/(2*e-1),
        f['At']:1+2*e*h*h/(F*(2*e-1)),f['As']:-1,
        f['Bt']:z*z,f['Bs']:-z*z,f['U']:z*z/2,
        x['ch']:1,x['sh']:0,x['eta1']:0,x['j']:1/(L*r),
        x['R3']:2*(1-L**-2+2*r*xp/L**2)/r**2,
        x['z1']:zp/L,x['phi1']:0,
        x['v'][0]:k1,x['v'][1]:k2,x['v'][2]:a/L,
        x['v'][3]:0,x['v'][4]:omega})
    p=s.Matrix([s.diff(x['L'],w) for w in x['v']])
    energy=(p.T*x['v'])[0]-x['L']
    expressions=[s.factor(q.subs(values,simultaneous=True)) for q in list(p)+[energy]]
    return s.lambdify((r,L,xp,z,zp,k1,k2,a,omega,e,xi),expressions,'numpy',cse=True)


class FiniteSourceWithShiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vacuum=solve_vacuum(eps=1e-8,end=80.)
        cls.source=build_source(cls.vacuum,xi=.1)
        cls.state=evaluate_source(cls.source,12000)

    def test_vacuum_is_regular_through_characteristic_boundary(self):
        q=self.vacuum; n=q['N_h']; L=q['L_h']
        theta=np.array([[2*n*n,n*L],[n*L,L*L]])
        self.assertGreater(np.min(np.linalg.eigvalsh(theta)),.01)
        self.assertAlmostEqual(n*n*np.linalg.inv(theta)[0,0],1.,places=12)
        self.assertGreater(n,.1)
        self.assertGreater(L,0)
        self.assertGreater(-n*q['j']/L,0)

    def test_full_direction_equation_not_only_gauge_fixed_equations(self):
        for r in [.97,1.01,1.1,1.5,2.,10.,60.]:
            d=vacuum_clock_and_residual(self.vacuum,r)
            self.assertLess(abs(d['direction_residual']),3e-6)
            raw=self.vacuum['inside'] if r<1 else self.vacuum['outside']
            nu,a,v,j=raw.sol(r); e=self.vacuum['eps']
            values=coefficients(r,a,v,j,e).astype(float)
            ap,jp=np.linalg.solve(values[:4].reshape(2,2),values[4:6])
            lp=vacuum_operator()['slope'](r,a,v,j,e,ap,jp)
            angular=angular_variation()(r,a,np.log(d['L']),v,j,e,ap,lp,jp)
            self.assertLess(abs(angular),1e-7)

    def test_vacuum_contains_regular_real_massive_psi_process(self):
        for xi in [.1,.05,-.05]:
            for r in [.95,.99,1.01,2.]:
                d=vacuum_clock_and_residual(self.vacuum,r,xi)
                self.assertGreater(d['mass_squared'],.999)
                self.assertGreater(d['N'],0)

    def test_energy_is_finite_asymptotic_canonical_charge(self):
        q=self.vacuum
        expected=16*np.pi*q['aL']+8*np.pi*q['eps']*q['aN']
        self.assertAlmostEqual(q['energy'],expected,places=11)
        self.assertGreater(q['energy'],0)
        self.assertLess(abs(q['aL']+q['aN']),2e-6)

    def test_source_is_compact_and_center_is_regular(self):
        b,bp,bpp=shell_profile(np.array([0.,.5,.88,.95,1.,2.]))
        np.testing.assert_array_equal(b,0)
        np.testing.assert_array_equal(bp,0)
        np.testing.assert_array_equal(bpp,0)
        d=self.state
        self.assertGreater(np.min(d['N']),.1)
        self.assertGreater(d['min_u'],.05)
        self.assertGreater(self.source['normal_derivative'],0)
        self.assertGreater(d['charge'],0)
        self.assertLess(abs(d['k1'][0]-d['k2'][0]),1e-10)

    def test_two_constraints_converge_on_computed_source(self):
        coarse=evaluate_source(self.source,4000)
        fine=evaluate_source(self.source,8000)
        self.assertLess(fine['max_h'],coarse['max_h']/8)
        self.assertLess(fine['max_hr'],coarse['max_hr']/8)
        self.assertLess(self.state['max_h'],1e-6)
        self.assertLess(self.state['max_hr'],1e-6)

    def test_initial_constraints_against_original_canonical_kernel(self):
        d=self.state; r=d['r']; L=d['L']; z=d['z']; zp=d['zp']
        xp=CubicSpline(r,np.log(L))(r,1)
        initial=self.source['fields'](r)
        result=independent_canonical()(r,L,xp,z,zp,d['k1'],d['k2'],initial['a'],
            self.source['normal_derivative']/self.source['amplitude'],self.vacuum['eps'],.1)
        p=np.array([np.broadcast_to(v,r.shape) for v in result[:5]])
        J=4*np.pi*L*r*r; momentum=J*p
        h0=result[5]
        D=(momentum[2]+2*J*.1*z*zp/L)/L
        h=h0+CubicSpline(r,D)(r,1)/J
        hr=(momentum[0]*xp+momentum[1]/r+momentum[3]*zp
            -CubicSpline(r,momentum[0])(r,1))/J
        self.assertLess(np.max(np.abs(h[10:-10])),2e-6)
        self.assertLess(np.max(np.abs(hr[10:-10])),2e-6)
        np.testing.assert_allclose(p[2],2*self.vacuum['eps']*(1+.1*z*z/2)*initial['a']/L,
                                   rtol=1e-12,atol=1e-14)

    def test_smooth_matching_to_external_vacuum(self):
        d=self.state; edge=vacuum_fields(self.vacuum,[self.source['radius']])
        self.assertLess(abs(d['L'][-1]-edge['L'][0]),1e-9)
        self.assertLess(abs(d['N'][-1]-np.exp(edge['nu'][0])),1e-10)
        self.assertLess(abs(d['k2'][-1]-edge['k2'][0]),1e-8)
        self.assertEqual(d['z'][-1],0.)
        self.assertEqual(d['v2'][-1],0.)

    def test_all_vacuum_modes_have_nonpositive_outgoing_speed_inside(self):
        # Точные передние скорости полного вакуумного оператора.
        speeds_squared=[1.,1.,1.,.5]  # обе Ψ, тензорная, векторная; скалярная=1.
        for r in [.95,.97,.99]:
            d=vacuum_clock_and_residual(self.vacuum,r)
            for u in speeds_squared:
                self.assertLess(d['N']/d['L']*(np.sqrt(u)-d['v']),0.)
        self.assertGreater(vacuum_clock_and_residual(self.vacuum,1.01)['outgoing'],0)

    def test_outgoing_characteristic_enters_inner_boundary(self):
        def ode(t,y):
            return [vacuum_clock_and_residual(self.vacuum,float(y[0]))['outgoing']]
        def reach_source(t,y):
            return y[0]-.951
        reach_source.terminal=True; reach_source.direction=-1
        ray=solve_ivp(ode,(0,10),[.97],events=reach_source,rtol=1e-9,atol=1e-11)
        self.assertTrue(ray.success)
        self.assertEqual(len(ray.t_events[0]),1)
        self.assertTrue(np.all(np.diff(ray.y[0])<0))
        self.assertLess(ray.y[0,-1],.952)


if __name__=='__main__':
    unittest.main()
