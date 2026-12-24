"""Независимые проверки причинного дефекта и конечного источника."""

import unittest
import sympy as s
from . import проверка_причинной_ветви as calc
from . import экспериментальный_отбор_динамики as previous


class CausalBranchTests(unittest.TestCase):
    def zero(self, value):
        if isinstance(value,(tuple,list,s.MatrixBase)):
            for item in value:
                self.zero(item)
        else:
            self.assertEqual(s.simplify(value),0)

    def test_positive_theta_all_finite_shifts(self):
        data = calc.radial_geometry()
        self.zero(data['theta'].det()-1)
        for v in (0,1,2,10):
            self.assertTrue(data['theta'].subs(data['v'],v).is_positive_definite)

    def test_normalization_and_reflection_inverse(self):
        data = calc.radial_geometry()
        self.zero((data['n'].T*data['theta'].inv()*data['n'])[0]-1)
        self.zero(calc.arbitrary_lift())

    def test_regression_old_configuration_has_minimal_trapping(self):
        data = calc.radial_geometry()
        v = data['v']
        q = next(x for x in data['null_polynomial'].free_symbols if str(x)=='q')
        self.zero(data['null_polynomial']-((q+v)**2-1))
        self.zero(data['null_polynomial'].subs(q,1-v))
        self.assertLess((1-v).subs(v,2),0)
        self.zero(previous.exact_vacuum_radial_check())

    def test_material_characteristic_covectors(self):
        data = calc.radial_geometry()
        v = data['v']
        w,k = s.symbols('w k',real=True)
        self.zero(data['principal']-(-(w+v*k)**2+k*k))

    def test_static_clock_loses_timelike_status(self):
        data=calc.radial_geometry()
        self.zero(data['g'][0,0].subs(data['v'],1))
        self.assertGreater(data['g'][0,0].subs(data['v'],2),0)
        self.zero((data['m'].T*data['g']*data['m'])[0]+1)

    def test_measured_speed_is_one_along_normal(self):
        data=calc.radial_geometry()
        e=s.Matrix([0,1])
        self.zero((e.T*data['g']*e)[0]-1)
        self.zero((e.T*data['g']*data['m'])[0])
        self.zero(((data['m']+e).T*data['g']*(data['m']+e))[0])

    def test_general_material_symbol_and_minimal_limit(self):
        polynomial,minimal=calc.material_symbol()
        u,z=s.symbols('u z')
        self.zero(minimal-z*z*(u-1)**2)
        self.assertEqual(s.degree(polynomial,u),2)

    def test_twist_equation_vanishes_before_spherical_reduction(self):
        self.zero(calc.twist_first_variation())

    def test_nonlinear_hamiltonian_and_momentum_constraints(self):
        self.zero(calc.spherical_constraints())

    def test_finite_source_mass_constraint_and_matching(self):
        data=calc.finite_source()
        r=data['r']
        self.zero(s.diff(data['mass'],r)-4*s.pi*r*r*data['density'])
        self.zero(data['mass'].subs(r,0))
        self.zero(s.limit(data['v2'],r,0))
        self.zero(data['v2'].subs(r,data['R'])-2*data['G']*data['total']/data['R'])
        self.assertTrue(data['total'].is_positive)

    def test_source_has_smooth_boundary_and_regular_center(self):
        data=calc.finite_source()
        r,R=data['r'],data['R']
        for order in range(4):
            self.zero(s.diff(data['f'],r,order).subs(r,R))
        self.zero(s.diff(data['f'],r).subs(r,0))
        self.assertEqual(s.series(data['mass'],r,0,4).removeO().as_leading_term(r).as_powers_dict()[r],3)

    def test_finite_nonzero_phase_charge_is_allowed(self):
        data=calc.finite_source()
        self.assertTrue(data['charge'].is_positive)
        self.zero(s.re(s.conjugate(data['p']*data['f'])*s.I*data['eps']*s.diff(data['f'],data['r'])))

    def test_compactness_family_has_no_constraint_bound_at_one(self):
        x,a,integral,v2=calc.compactness_family()
        self.assertGreater(integral,0)
        self.zero(v2.subs(x,1)-a)
        self.zero(s.limit(v2,x,0))
        for compactness in (s.Rational(1,2),1,2):
            self.assertGreater(v2.subs({x:s.Rational(1,2),a:compactness}),0)
        self.assertLess(1-s.sqrt(a).subs(a,2),0)

    def test_future_null_expansions_both_negative(self):
        r=s.symbols('r',positive=True)
        self.assertTrue((2*(1-s.sqrt(2))/r).is_negative)
        self.assertTrue((-2*(1+s.sqrt(2))/r).is_negative)

    def test_spherical_boundary_mass_and_finite_energy(self):
        self.zero(calc.mass_balance())
        self.zero(calc.standard_energy_slice())
        data=calc.finite_source()
        energy=data['total'].subs({data['p']:1,data['eps']:1,data['mu']:1,data['R']:1,data['z']:1})
        self.assertTrue(energy.is_finite)
        self.assertGreater(energy,0)

    def test_exterior_outgoing_signal_delay_integrates_exactly(self):
        self.zero(calc.exterior_ray_primitive())

    def test_reciprocity_is_preserved(self):
        self.zero(calc.reciprocal_sources())

    def test_reduced_joint_symbol_has_one_wave_cone(self):
        residual,matter=calc.joint_minimal_symbol()
        self.zero(residual)
        self.zero(matter)


if __name__=='__main__':
    unittest.main()
