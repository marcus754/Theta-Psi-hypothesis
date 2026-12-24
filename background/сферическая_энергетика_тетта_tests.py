"""Проверки сферической энергетики; геометрия сверяется отдельно от гессиана."""

import unittest
import sympy as s
from . import сферическая_энергетика_тетта as calc


def direct_geometry():
    t,r=s.symbols('t r')
    n,l,b,h,rad=[s.Function(v)(t,r) for v in ('N','L','beta','eta','R')]
    coords=(t,r)
    g=s.Matrix([[-n*n+l*l*b*b,l*l*b],[l*l*b,l*l]])
    inverse=g.inv()
    gamma=[[[sum(inverse[a,d]*(s.diff(g[d,c],coords[e])
                 +s.diff(g[d,e],coords[c])-s.diff(g[e,c],coords[d]))/2
                 for d in range(2)) for c in range(2)] for e in range(2)] for a in range(2)]
    m=s.Matrix([s.cosh(h)/n,-b*s.cosh(h)/n+s.sinh(h)/l])
    normal=s.Matrix([s.sinh(h)/n,-b*s.sinh(h)/n+s.cosh(h)/l])
    acceleration=s.Matrix([sum(m[a]*s.diff(m[e],coords[a])
                      +sum(gamma[e][a][d]*m[a]*m[d] for d in range(2))
                      for a in range(2)) for e in range(2)])
    projected=(normal.T*g*acceleration)[0]
    expansion=(s.diff(n*l*rad**2*m[0],t)+s.diff(n*l*rad**2*m[1],r))/(n*l*rad**2)
    k1=(s.diff(l,t)-s.diff(b*l,r))/(n*l)
    k2=(s.diff(rad,t)-b*s.diff(rad,r))/(n*rad)
    e0=(s.diff(h,t)-b*s.diff(h,r))/n
    e1=s.diff(h,r)/l
    a=s.diff(n,r)/(n*l)
    expected_a=s.cosh(h)*(e0+a)+s.sinh(h)*(k1+e1)
    expected_t=s.sinh(h)*(e0+a)+s.cosh(h)*(k1+e1)+2*(s.cosh(h)*k2+s.sinh(h)*s.diff(rad,r)/(l*rad))
    return s.simplify(s.expand(projected-expected_a)),s.simplify(s.expand(expansion-expected_t))


class SphericalEnergyTests(unittest.TestCase):
    def zero(self,value):
        if isinstance(value,(list,tuple,s.MatrixBase)):
            for item in value:
                self.zero(item)
        else:
            self.assertEqual(s.simplify(value),0)

    def test_frame_invariants_from_connection(self):
        self.zero(direct_geometry())

    def test_exact_quadratic_decomposition_at_any_tilt(self):
        x=calc.spherical_lagrangian(); v=x['v']
        expected=(v.T*x['M']*v)[0]/2+(x['b'].T*v)[0]+x['c']
        self.zero(s.expand(x['L']-expected))

    def test_canonical_momenta_before_time_gauge(self):
        x=calc.spherical_lagrangian()
        momenta=s.Matrix([s.diff(x['L'],v) for v in x['v']])
        self.zero(momenta-x['M']*x['v']-x['b'])

    def test_legendre_density_with_spatial_offsets(self):
        x=calc.spherical_lagrangian();v=x['v']
        p=s.Matrix([s.diff(x['L'],w) for w in v])
        self.zero(s.expand((p.T*v)[0]-x['L']-(v.T*x['M']*v)[0]/2+x['c']))

    def test_aligned_full_kinetic_matrix(self):
        actual,expected,_=calc.aligned_kinetic()
        self.zero(actual-expected)

    def test_aligned_linear_spatial_and_phase_terms(self):
        actual,expected=calc.aligned_linear()
        self.zero(actual-expected)

    def test_regular_branch_determinant(self):
        actual,_,block=calc.aligned_kinetic();f=calc.spherical_lagrangian()['coeff']
        self.zero(s.factor(actual.det())-6*f['ca']*(f['cs']-2*f['F'])*block.det())

    def test_explicit_inverse_energy_coefficients(self):
        matrix,adjugate,determinant=calc.aligned_block_inverse()
        self.zero(matrix*adjugate-determinant*s.eye(3))

    def test_homogeneous_limit_matches_existing_coefficients(self):
        x=calc.spherical_lagrangian();f=x['coeff'];v=x['v'];h=s.symbols('H')
        reduced=x['L'].subs({x['ch']:1,x['sh']:0,x['eta1']:0,x['j']:0,x['z1']:0,x['phi1']:0,x['R3']:0,
                              v[0]:h,v[1]:h,v[2]:0})
        expected=(6*f['F']+s.Rational(9,2)*f['ct'])*h*h
        expected+=(6*f['Fz']+3*f['dr'])*h*v[3]+3*f['dk']*h*v[4]
        expected+=(f['At']*v[3]**2+2*f['Ct']*v[3]*v[4]+f['Bt']*v[4]**2)/2
        expected+=3*f['ell']*h+f['nu']*v[4]-f['U']
        self.zero(s.expand(reduced-expected))

    def test_variable_F_boundary_has_correct_sign(self):
        self.zero(calc.curvature_boundary_identity())

    def test_intrinsic_spatial_curvature_is_flat_for_standard_radius(self):
        r=s.symbols('r');rad=s.Function('R')(r);ell=s.Function('L')(r)
        self.zero(calc.curvature_spatial_identity().subs({rad:r,ell:1}).doit())

    def test_lapse_and_shift_derivatives_give_constraints(self):
        self.zero(calc.canonical_lapse_shift())

    def test_asymptotic_energy_matches_newtonian_normalization(self):
        energy,weak=calc.asymptotic_charge()
        r,f,ca,al,an=s.symbols('r F ca aL aN',positive=True)
        self.zero(energy-16*s.pi*f*al-4*s.pi*ca*an)
        self.zero(weak)

    def test_phase_schur_combination_includes_F_derivative(self):
        f=calc.spherical_lagrangian()['coeff']
        expected=s.Matrix([[f['ct']+4*f['F']/3-f['dk']**2/f['Bt'],
                            f['dr']+2*f['Fz']-f['dk']*f['Ct']/f['Bt']],
                           [f['dr']+2*f['Fz']-f['dk']*f['Ct']/f['Bt'],
                            f['At']-f['Ct']**2/f['Bt']]])
        self.zero(calc.phase_schur()-expected)

    def test_global_charge_conservation_does_not_freeze_local_density(self):
        t,r=s.symbols('t r')
        current=r*(1-r);density=-t*s.diff(current,r)
        self.zero(s.diff(density,t)+s.diff(current,r))
        self.zero(s.integrate(density,(r,0,1)))
        self.assertNotEqual(s.diff(density,t),0)

    def test_cartesian_complex_components_preserve_canonical_one_form(self):
        z,phi,pz,pp,dz,dp=s.symbols('z phi pz pp dz dp',nonzero=True)
        p1=pz*s.cos(phi)-pp*s.sin(phi)/z
        p2=pz*s.sin(phi)+pp*s.cos(phi)/z
        d1=s.cos(phi)*dz-z*s.sin(phi)*dp
        d2=s.sin(phi)*dz+z*s.cos(phi)*dp
        self.zero(p1*d1+p2*d2-pz*dz-pp*dp)

    def test_shift_generator_has_density_weight_for_radial_scale(self):
        # x=ln L меняется как δx=ξx'+ξ'; остальные q — радиальные скаляры.
        r=s.symbols('r');p=s.Function('p')(r);xi=s.Function('xi')(r);x=s.Function('x')(r)
        before=p*(xi*s.diff(x,r)+s.diff(xi,r))
        after=xi*(p*s.diff(x,r)-s.diff(p,r))
        self.zero(before-after-s.diff(xi*p,r))

    def test_phase_chart_singularity_is_not_vacuum_kinetic_degeneracy(self):
        z,phi,f,g,h=s.symbols('z phi f g h',real=True)
        polar=s.Matrix([[f+z*z*g,z**3*h],[z**3*h,z*z*f]])
        jacobian=s.Matrix([[s.cos(phi),-z*s.sin(phi)],
                           [s.sin(phi),z*s.cos(phi)]])
        cart=jacobian.inv().T*polar*jacobian.inv()
        self.zero(cart.applyfunc(lambda value:s.limit(s.trigsimp(value),z,0))-f*s.eye(2))


if __name__=='__main__':
    unittest.main()
