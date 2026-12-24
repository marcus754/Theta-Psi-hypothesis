"""Независимые проверки нормировки, связей, смешения и измерительных условий."""
import unittest
import numpy as np
import sympy as s
from .полный_символ_наблюдателя import (
    full_symbol, reduced_symbol, scalar_blocks, sample_parameters,
    common_cone_conditions, zero_acceleration_branch,
)
from .измерение_света_наблюдателем import (
    mode_spectrum, project_signal, mirror_round_trip, observer_frequency,
    coordinate_speed,
)


class FullSymbolTests(unittest.TestCase):
    def test_normalization_solved(self):
        self.assertEqual(full_symbol()['nab'][:,0],s.zeros(4,1))

    def test_four_gauge_directions(self):
        x=full_symbol()
        self.assertEqual((x['matrix']*x['gauge']).applyfunc(s.simplify),s.zeros(15,4))
        self.assertEqual(x['gauge'].subs({x['w']:2,x['k']:3}).rank(),4)

    def test_rotated_gauge_directions(self):
        x=full_symbol((s.Rational(3,5),0,s.Rational(4,5)))
        self.assertEqual((x['matrix']*x['gauge']).applyfunc(s.simplify),s.zeros(15,4))

    def test_auxiliary_domain(self):
        x=reduced_symbol(); c=x['coeff']; k=x['k']
        expected=c['ca']*k**8*(2*c['F']-c['cs'])**2*(2*c['cs']+3*c['ct'])/48
        self.assertEqual(s.factor(x['aux_det']-expected),0)

    def test_auxiliary_equations_not_blind_inverse(self):
        x=reduced_symbol()
        residual=x['auxiliary']*x['aux_solution']+x['coupling']
        self.assertEqual(residual.applyfunc(s.simplify),s.zeros(4,7))

    def test_independent_stationary_action(self):
        x=reduced_symbol(); p=s.Matrix(x['physical']); a=x['aux_solution']*p
        lag=x['fixed'].subs(dict(zip(x['aux'],a)),simultaneous=True)
        expected=(p.T*x['reduced']*p)[0]/2
        self.assertEqual(s.factor(lag-expected),0)

    def test_tensor_and_vector_known_limit(self):
        x=reduced_symbol(); c=x['coeff']; m=x['reduced']; w=x['w']; k=x['k']
        p=x['physical']; F,ca,cs,cw=[c[a] for a in ('F','ca','cs','cw')]
        tensor=(cs-2*F)*w*w/2-F*k*k
        vector=ca*w*w-(2*F*cs/(cs-2*F)-cw)*k*k/2
        for name,expected in [('h12',tensor),('p1',vector),('p2',vector)]:
            i=p.index(s.Symbol(name))
            self.assertEqual(s.factor(m[i,i]-expected),0)

    def test_odd_terms_are_principal_boundary(self):
        x=full_symbol()
        for a in ('hr','hk'):
            self.assertEqual(s.simplify(s.diff(x['lag'],x['coeff'][a])),0)
        # На фоне с градиентами эти члены не удаляются из полных уравнений.

    def test_scalar_block_and_no_unaccounted_cross_terms(self):
        x,b,K,G=scalar_blocks()
        self.assertEqual((b-x['w']**2*K+x['k']**2*G).applyfunc(s.simplify),s.zeros(3))
        inds=[x['physical'].index(s.Symbol(a)) for a in ('p1','p2','h12')]
        others=[i for i in range(7) if i not in inds]
        self.assertEqual(x['reduced'].extract(inds,others),s.zeros(3,4))

    def test_common_cone_derived(self):
        x,b,K,G=scalar_blocks()
        self.assertEqual((K-G).subs(common_cone_conditions(),simultaneous=True)
                         .applyfunc(s.simplify),s.zeros(3))

    def test_stable_counterexample(self):
        z=mode_spectrum(sample_parameters())
        self.assertGreater(min(z['kinetic_eigenvalues']),0)
        self.assertGreater(min(z['gradient_eigenvalues']),0)
        self.assertGreater(max(z['scalar_speed_squared'])-min(z['scalar_speed_squared']),.9)
        self.assertLess(z['relative_eigen_residual'],1e-13)

    def test_zero_ca_constraint_is_not_inverted(self):
        x=full_symbol(); z=zero_acceleration_branch(); c=x['coeff']
        T,r,p=s.symbols('T r phase')
        expected=x['k']**2*(s.sqrt(2)*c['F']*T+(2*c['FR']-c['er'])*r-c['ek']*p)/2
        self.assertEqual(s.factor(z['constraint']-expected),0)
        self.assertEqual(s.factor(z['constraint'].subs(T,z['trace_solution'])),0)

    def test_vacuum_cartesian_continuity(self):
        x,b,K,G=scalar_blocks(); c=x['coeff']
        R,ft,fs=s.symbols('R ft fs',positive=True)
        subs={c['FR']:R,c['dr']:2*R,c['dk']:3*R**2,
              c['er']:4*R,c['ek']:5*R**2,c['At']:ft+R**2,
              c['Bt']:R**2*ft,c['Ct']:R**3,c['As']:fs+2*R**2,
              c['Bs']:R**2*fs,c['Cs']:2*R**3}
        transform=s.diag(1,1,1/R)
        kt=transform*K.subs(subs)*transform
        gt=transform*G.subs(subs)*transform
        for i in range(3):
            for j in range(3):
                limk=s.limit(kt[i,j],R,0); limg=s.limit(gt[i,j],R,0)
                if i==j and i>0:
                    self.assertEqual(s.simplify(limk-ft),0); self.assertEqual(s.simplify(limg+fs),0)
                elif i!=j:
                    self.assertEqual(limk,0); self.assertEqual(limg,0)

    def test_generic_rank_and_number(self):
        x=full_symbol(); c=x['coeff']
        subs={c[a]:b for a,b in sample_parameters().items()}
        subs.update({x['w']:2,x['k']:3})
        self.assertEqual(x['matrix'].subs(subs).rank(),11)
        self.assertEqual(reduced_symbol()['reduced'].shape,(7,7))


class MeasurementTests(unittest.TestCase):
    def test_arbitrary_conditional_observers(self):
        rng=np.random.default_rng(320)
        for _ in range(100):
            e=rng.normal(size=3); e/=np.linalg.norm(e)
            v=rng.normal(size=3); v*=rng.uniform(0,.99)/np.linalg.norm(v)
            self.assertAlmostEqual(project_signal(e,v),1,places=12)

    def test_round_trip_common_cone(self):
        for v in (0,.2,.6,.99):
            self.assertAlmostEqual(mirror_round_trip(1,v),1)
            self.assertAlmostEqual(mirror_round_trip(1,v,'perpendicular'),1)

    def test_round_trip_exposes_preferred_state(self):
        self.assertAlmostEqual(mirror_round_trip(.8,.6),.546875)
        self.assertAlmostEqual(mirror_round_trip(.8,.6,'perpendicular'),.6614378277661478)

    def test_frequency_does_not_equal_internal_clock_rate(self):
        self.assertAlmostEqual(observer_frequency(np.array([-2.,0,0,2.]),[0,0,.6]),1)
        self.assertRaises(ValueError,observer_frequency,np.array([-1.,0,0,1.]),[0,0,1.])

    def test_coordinate_plus_observer_speed_is_calibrated(self):
        self.assertAlmostEqual(coordinate_speed(.3,1,.8,2),.7)

    def test_synchronization_enters_coordinate_relation(self):
        # dτ=γ(dt−v dx), dℓ=γ(dx−v dt) даёт q=(v+c)/(1+vc).
        v=.3; gamma=1/np.sqrt(1-v*v)
        self.assertAlmostEqual(coordinate_speed(v,1,gamma,gamma,-gamma*v),1)

    def test_massless_limit_has_no_normalizable_rest(self):
        mu,k=s.symbols('mu k',positive=True)
        om=s.sqrt(mu**2+k**2); v=s.diff(om,k)
        phase=s.simplify(om-k*v)
        self.assertEqual(phase,mu**2/om)
        self.assertEqual(s.limit(v,mu,0),1)
        self.assertEqual(s.limit(phase,mu,0),0)
        self.assertEqual(s.limit(om/mu,mu,0),s.oo)

    def test_two_previous_calibrations_need_dictionary(self):
        a,c,k,mu=s.symbols('a c k mu',positive=True)
        self.assertEqual(s.simplify((c*c*k*k+mu*mu)
                         -(c*c*k*k+mu*mu*a*a)-mu*mu*(1-a*a)),0)


if __name__=='__main__':
    unittest.main()
