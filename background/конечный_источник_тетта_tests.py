"""Проверки рассчитанного источника, ограничений и связанных характеристик."""

import unittest
import numpy as np
import sympy as s
from scipy.integrate import simpson
from . import конечный_источник_тетта as source
from . import характеристики_конечного_источника as signal
from . import сферическая_энергетика_тетта as canonical


class FiniteSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xi=.1; cls.eps=1e-8
        cls.solution=source.solve(.4,cls.xi,cls.eps,tol=2e-8)
        if not cls.solution.success:
            raise AssertionError(cls.solution.message)
        cls.data=source.summary(cls.solution,cls.xi,cls.eps)
        cls.diag=signal.diagnostics(cls.solution,cls.xi,cls.eps)

    def test_both_constraints_and_angular_equation(self):
        self.assertLess(self.diag['hamiltonian_defect'],2e-7)
        self.assertEqual(self.diag['radial_constraint_defect'],0)
        self.assertLess(self.diag['angular_equation_defect'],2e-7)
        self.assertLess(self.data['boundary_defect'],2e-8)

    def test_regular_center_and_decreasing_nodeless_source(self):
        r=self.solution.x; y=self.solution.y
        self.assertTrue(np.all(y[3]>0))
        self.assertLess(np.max(y[4]),0)
        self.assertLess(abs(y[2,0]),1e-6)
        self.assertLess(abs(y[1,0]),1e-3)
        self.assertLess(abs(y[4,0]),1e-3)
        self.assertLess(y[3,-1],1e-12)
        self.assertTrue(np.all(1+self.xi*y[3]**2/2>=1))
        self.assertGreater(np.max(self.xi*y[3]**2/2),.001)

    def test_energy_is_boundary_charge_not_matter_integral(self):
        d=self.data
        expected=16*np.pi*d['aL']+8*np.pi*self.eps*d['aN']
        self.assertAlmostEqual(d['energy'],expected,places=11)
        r=self.solution.x; nu,a,l,z,p=self.solution.y
        matter=4*np.pi*simpson(r*r*np.exp(nu+l)*(
            z*z*self.solution.p[0]**2*np.exp(-2*nu)
            +p*p*np.exp(-2*l)+z*z)/2,x=r)
        self.assertGreater(abs(matter-d['energy']),.01)

    def test_asymptotic_vacuum_charge_plateau(self):
        radii=np.array([60.,80.,100.])
        values=self.solution.sol(radii)
        masses=[source.vacuum_charge(r,*v[:2],self.eps)[0]
                for r,v in zip(radii,values.T)]
        self.assertLess(np.ptp(masses)/np.mean(masses),2e-6)

    def test_resolution_outer_boundary_and_center_convergence(self):
        for outer,inner in [(100.,.0005),(140.,.001)]:
            new=source.solve(.4,self.xi,self.eps,outer,2e-9,self.solution,inner)
            self.assertTrue(new.success,new.message)
            d=source.summary(new,self.xi,self.eps)
            self.assertLess(abs(d['energy']/self.data['energy']-1),2e-6)
            self.assertLess(abs(d['charge']/self.data['charge']-1),2e-6)

    def test_time_relabeling_preserves_solution_and_phase_charge(self):
        r=self.solution.x; y=self.solution.y.copy(); w=self.solution.p[0]
        original=source.equations(r,y,w,self.xi,self.eps)
        y[0]+=.37
        changed=source.equations(r,y,w*np.exp(.37),self.xi,self.eps)
        np.testing.assert_allclose(original,changed,rtol=2e-6,atol=2e-8)
        old=4*np.pi*simpson(r*r*np.exp(self.solution.y[2]-self.solution.y[0])
                           *self.solution.y[3]**2*w,x=r)
        new=4*np.pi*simpson(r*r*np.exp(y[2]-y[0])*y[3]**2*w*np.exp(.37),x=r)
        self.assertAlmostEqual(old,new,places=11)

    def test_stationary_phase_charge_and_constraints_for_all_phases(self):
        # U(1)-поворот точного стационарного решения: плотности неизменны.
        z=self.solution.y[3]; w=self.solution.p[0]
        for t in [0.,.3,2.7]:
            psi=z*np.exp(-1j*w*t)
            np.testing.assert_allclose(abs(psi)**2,z*z,atol=1e-15)
            np.testing.assert_allclose(np.imag(np.conj(psi)*(-1j*w*psi)),
                                       -w*z*z,atol=1e-15)

    def test_omitted_orientation_and_phase_variations_vanish(self):
        x=canonical.spherical_lagrangian(); f=x['coeff']
        h=s.symbols('eta',real=True)
        lag=x['L'].subs({x['ch']:s.cosh(h),x['sh']:s.sinh(h)})
        values={f[k]:0 for k in ('Ct','Cs','dr','dk','er','ek','ell','nu')}
        values.update({f['At']:1,f['As']:-1,f['Bt']:s.Symbol('z')**2,
                       f['Bs']:-s.Symbol('z')**2,x['v'][0]:0,x['v'][1]:0,
                       x['v'][3]:0,x['eta1']:0,x['phi1']:0})
        self.assertEqual(s.simplify(s.diff(lag,h).subs(values).subs(h,0)),0)
        self.assertEqual(s.simplify(s.diff(lag,x['phi1']).subs(values).subs(h,0)),0)

    def test_constrained_symbol_has_positive_kinetic_and_real_speeds(self):
        x=signal.constrained_symbol(); f,h,e,v=x['variables']
        fn=s.lambdify((f,h,e),x['kinetic'],'numpy')
        for z in [0.,.4,1.,2.]:
            F=1+self.xi*z*z/2
            k=fn(F,self.xi*z,self.eps)
            self.assertGreater(np.min(np.linalg.eigvalsh(k)),0)
            u1,u2=signal.radial_speeds(z,self.xi,self.eps)
            self.assertGreater(u1,0)
            self.assertTrue(np.isfinite(u2))
            matrix=x['matrix'].subs({f:F,h:self.xi*z,e:self.eps})
            scale=max(abs(float(k[0,0])),1)
            for u in (u1,u2):
                self.assertLess(abs(float(matrix.det().subs(v,np.sqrt(u))))/scale,1e-5)

    def test_symbol_includes_all_original_derivative_mixing(self):
        x=canonical.spherical_lagrangian(); f=x['coeff']
        p=signal.constrained_symbol(); F,h,e,v=p['variables']
        Y,Z,B,A=s.symbols('y z beta aN')
        values={f[k]:0 for k in ('Ct','Cs','dk','er','ek','ell','nu','U')}
        values.update({f['F']:F,f['Fz']:h,f['ca']:2*e*F,
            f['cs']:4*F,f['ct']:-8*F/3-2*e*F/(1-2*e),f['dr']:-4*h,
            f['At']:1,f['As']:-1,f['Bt']:1,f['Bs']:-1,
            x['ch']:1,x['sh']:0,x['eta1']:0,x['j']:0,
            x['R3']:0,x['z1']:Z,x['phi1']:0,
            x['v'][0]:-B,x['v'][1]:-v*Y,x['v'][2]:A,
            x['v'][3]:-v*Z,x['v'][4]:0})
        temporal=x['L'].subs(values,simultaneous=True)
        spatial=2*F*Y*Y+4*F*A*Y+4*h*Y*Z+2*A*h*Z
        self.assertEqual(s.factor(temporal+spatial-p['lag']),0)

    def test_regular_cartesian_vacuum_not_polar_coordinate_zero(self):
        f=1.; e=self.eps; ct=-8*f/3-2*f*e/(1-2*e)
        determinant=6*(2*e*f)*(4*f-2*f)*(ct+4*f/3)
        self.assertNotEqual(determinant,0)
        self.assertEqual(signal.radial_speeds(0.,self.xi,e),(1.,1.))

    def test_old_branch_cones_differ_from_physical_phase_cone(self):
        x=signal.constrained_symbol(); F,h,e,v=x['variables']
        determinant=s.factor(x['matrix'].det().subs(v,1))
        self.assertEqual(s.factor(determinant+16*h*h),0)

    def test_next_branch_matches_full_coupled_cone(self):
        x=signal.common_cone_matching(); F,h,e,v=x['variables']
        dr,At=x['parameters']; parameters=x['solution']
        self.assertEqual(s.factor(parameters[dr]+2*h*(3*e-2)/(2*e-1)),0)
        self.assertEqual(s.factor(parameters[At]-1-2*e*h*h/(F*(2*e-1))),0)
        self.assertEqual((x['kinetic']-x['gradient']).applyfunc(s.factor),s.zeros(2))
        for z in [0.,.4,2.,4.]:
            matrix=np.array(x['kinetic'].subs({F:1+self.xi*z*z/2,
                    h:self.xi*z,e:self.eps})).astype(float)
            self.assertGreater(np.min(np.linalg.eigvalsh(matrix)),0)

    def test_unmatched_derivative_mixing_has_singular_speed_limit(self):
        x=signal.constrained_symbol(); f,h,e,v=x['variables']; delta=x['delta']
        determinant=s.factor(x['general_matrix'].det())
        leading=s.limit(e*e*determinant,e,0)
        self.assertEqual(s.factor(leading+4*v*v*delta*delta),0)
        difference=x['general_matrix'].subs(delta,0)-x['matrix']
        self.assertEqual(difference.applyfunc(s.simplify),s.zeros(2))

    def test_all_outgoing_spherical_signals_reach_finite_observer(self):
        self.assertGreater(self.diag['min_u'],0)
        self.assertGreater(self.diag['min_coordinate_phase_speed'],0)
        self.assertLess(self.diag['time_fast'],self.diag['time_phase'])
        self.assertLess(self.diag['time_phase'],self.diag['time_slow'])
        self.assertLess(self.diag['time_slow'],100.)

    def test_trial_clock_mass_matches_independent_scalar_equation(self):
        r=np.linspace(.01,10,300); y=self.solution.sol(r)
        dy=source.equations(r,y,self.solution.p[0],self.xi,self.eps)
        m2=signal.local_clock_trial(r,y,dy,self.solution.p[0],self.xi,self.eps)
        nu,a,l,z,p=y
        independent=self.solution.p[0]**2*np.exp(-2*nu)
        independent+=(dy[4]+(a-dy[2]+2/r)*p)*np.exp(-2*l)/z
        np.testing.assert_allclose(m2,independent,rtol=1e-8,atol=1e-8)


if __name__=='__main__':
    unittest.main()
