"""Проверки разложения и ведущей связи Θ–Ψ."""
import unittest
import sympy as sp
from волновые_степени_свободы import expressions, probe_response, conserved_source_response
from волновые_степени_свободы import isotropic_vacuum_blocks
from волновые_степени_свободы import full_velocity_structure


class WaveTests(unittest.TestCase):
    def test_ten_dynamical_massless_components(self):
        e = expressions()
        self.assertEqual(e['weights'].rank(), 10)
        self.assertEqual(e['potential_hessian'], sp.zeros(10))

    def test_source_couplings(self):
        e = expressions()
        rho = e['velocity']**2/2+e['c']**2*e['gradient'].dot(e['gradient'])/2+e['W']
        self.assertEqual(sp.simplify(sp.diff(e['interaction'], e['u'])-rho), 0)
        for i in range(3):
            self.assertEqual(sp.diff(e['interaction'], e['w'][i]),
                             -e['c']*e['velocity']*e['gradient'][i])

    def test_tensor_projection_is_rank_two(self):
        e = expressions()
        projected = e['projected']
        self.assertEqual(projected*e['n'], sp.zeros(3, 1))
        self.assertEqual(sp.trace(projected), 0)
        self.assertEqual(sp.Matrix(list(projected)).jacobian(e['q'][1:7]).rank(), 2)
        self.assertEqual(sp.trace(e['plus']*e['plus']), 1)
        self.assertEqual(sp.trace(e['cross']*e['cross']), 1)
        self.assertEqual(sp.trace(e['plus']*e['cross']), 0)

    def test_spin_two_rotation(self):
        e = expressions()
        angle = sp.Symbol('angle', real=True)
        rotation = sp.Matrix([[sp.cos(angle), -sp.sin(angle), 0],
                              [sp.sin(angle), sp.cos(angle), 0], [0, 0, 1]])
        rotated = rotation*e['plus']*rotation.T
        expected = sp.cos(2*angle)*e['plus']+sp.sin(2*angle)*e['cross']
        self.assertEqual((rotated-expected).applyfunc(sp.trigsimp), sp.zeros(3))

    def test_tensor_source_needs_anisotropic_stress(self):
        e = expressions()
        isotropic = sp.eye(3)*sp.Symbol('pressure')
        self.assertEqual(sp.trace(e['plus']*isotropic), 0)
        self.assertEqual(sp.trace(e['cross']*isotropic), 0)
        anisotropic = sp.diag(1, 0, 0)
        self.assertNotEqual(sp.trace(e['plus']*anisotropic), 0)

    def test_same_traceless_source_has_unsuppressed_nontransverse_part(self):
        # Одна компонента спектра источника; не модель связанного тела.
        source = sp.diag(1, -1, 0)
        n = sp.Matrix([1, 0, 0])
        p = sp.eye(3)-n*n.T
        tensor = p*source*p-p*sp.trace(p*source)/2
        remainder = source-tensor
        self.assertEqual(sp.trace(tensor*remainder), 0)
        self.assertEqual(sp.trace(tensor*tensor), sp.Rational(1, 2))
        self.assertEqual(sp.trace(remainder*remainder), sp.Rational(3, 2))

    def test_all_spatial_tensor_components_have_same_kinetic_weight(self):
        e = expressions()
        spatial = e['weights'][1:7, 1:7]
        self.assertEqual(spatial, sp.eye(6)*spatial[0, 0])

    def test_homogeneous_stationarity_equations(self):
        e = expressions()
        u = e['u']
        scale, lx, lw = e['potential_parameters']
        self.assertEqual(sp.expand(sp.diff(e['potential'], u)-2*scale*(sp.sinh(u)-u)), 0)
        x = e['q'][1:7]
        x_norm = sum(value**2 for value in x)
        for value in x:
            self.assertEqual(sp.expand(sp.diff(e['potential'], value)-4*lx*x_norm*value), 0)
        for value in e['w']:
            self.assertEqual(sp.expand(sp.diff(e['potential'], value)
                                       -4*lw*e['w'].dot(e['w'])*value), 0)

    def test_scalar_potential_has_strict_monotone_stationarity_function(self):
        # d(sinh u-u)/du=2 sinh²(u/2): положительна вне нуля.
        u = expressions()['u']
        self.assertEqual(sp.trigsimp(sp.diff(sp.sinh(u)-u, u)-2*sp.sinh(u/2)**2), 0)
        self.assertEqual((sp.sinh(u)-u).subs(u, 0), 0)

    def test_quartic_minimum_not_quadratic_mass(self):
        e = expressions()
        u = e['u']
        scale = e['potential_parameters'][0]
        scalar = e['potential'].subs(dict.fromkeys(e['q'][1:], 0))
        self.assertEqual(sp.series(scalar, u, 0, 6).removeO(), scale*u**4/12)

    def test_radar_and_differential_observable_ranks(self):
        e = probe_response()
        self.assertEqual(e['radar_map'].rank(), 6)
        self.assertEqual(len(e['radar_map'].nullspace()), 4)
        self.assertEqual(e['differential_map'].rank(), 5)

    def test_correlated_perturbations_can_cancel_in_radar(self):
        e = probe_response()
        # X=sym(n w)+u nn: отклик исчезает для произвольных u,w.
        x = e['q'][1:7]
        w = e['w']
        substitutions = dict(zip(x, [0, 0, e['u']+w[2], 0,
                                     w[0]/sp.sqrt(2), w[1]/sp.sqrt(2)]))
        self.assertEqual(e['radar'].subs(substitutions), sp.zeros(3))

    def test_clock_cancels_common_propagation_u(self):
        u, x, change, epsilon = sp.symbols('u x change epsilon', real=True)
        # Ведущий двусторонний ход: длина/(1-u+Xnn); темп часов 1-u.
        elapsed = (1+epsilon*change)*(1-epsilon*u)/(1-epsilon*u+epsilon*x)
        self.assertEqual(sp.simplify(sp.diff(elapsed, epsilon).subs(epsilon, 0)), change-x)

    def test_probe_acceleration_from_linear_hamiltonian(self):
        c, mass = sp.symbols('c mass', positive=True)
        p = sp.Matrix(sp.symbols('p0:3', real=True))
        w = sp.Matrix(sp.symbols('w0:3', real=True))
        u = sp.Symbol('u', real=True)
        h = mass*(1-u)+c*c*p.dot(p)/(2*mass)-c*w.dot(p)
        velocity = sp.Matrix([sp.diff(h, value) for value in p])
        self.assertEqual(velocity.subs(dict.fromkeys(p, 0)), -c*w)
        self.assertEqual(sp.hessian(h, p), c*c/mass*sp.eye(3))
        self.assertEqual(sp.diff(h, u), -mass)

    def test_conserved_source_vector_adds_instead_of_cancelling(self):
        e = conserved_source_response()
        for i in (0, 1):
            coefficient = sp.diff(e['response'][i, 2], e['stress'][i, 2])
            self.assertEqual(sp.simplify(coefficient-1/e['ax']-1/(2*e['aw'])), 0)
            self.assertTrue(coefficient.is_positive)

    def test_scalar_response_survives_and_isotropic_lagrangian_drops_out(self):
        e = conserved_source_response()
        self.assertEqual(sp.diff(e['scalar'], e['matter_lagrangian']), 0)
        expected = ((e['stress'][2, 2]-(e['stress'][0, 0]+e['stress'][1, 1])/2)/e['ax']
                    +e['stress'][2, 2]*(1/e['aw']+1/e['au']))
        self.assertEqual(sp.simplify(e['scalar']-expected), 0)

    def test_pure_transverse_traceless_source_stays_tensor(self):
        e = conserved_source_response()
        t = e['stress']
        substitutions = {t[1, 1]: -t[0, 0], t[2, 2]: 0, t[0, 2]: 0, t[1, 2]: 0}
        self.assertEqual(e['scalar'].subs(substitutions), 0)
        self.assertEqual(e['response'][0, 2].subs(substitutions), 0)
        self.assertEqual(sp.simplify(e['response'][0, 0]-e['response'][1, 1]),
                         (t[0, 0]-t[1, 1])/e['ax'])

    def test_isotropic_tensor_mass_is_common_to_five_components(self):
        e = isotropic_vacuum_blocks()
        self.assertEqual(e['gram'], sp.eye(5))
        for tensor in e['basis']:
            self.assertEqual(sp.trace(tensor), 0)

    def test_isotropic_gradient_can_distinguish_propagation_sectors(self):
        e = isotropic_vacuum_blocks()
        self.assertEqual(e['divergence'], sp.diag(0, 0, sp.Rational(1, 2),
                                                 sp.Rational(1, 2), sp.Rational(2, 3)))

    def test_gradient_correction_does_not_remove_modes_or_gap_at_zero_momentum(self):
        e = isotropic_vacuum_blocks()
        k, c, beta, weight = sp.symbols('k c beta weight', positive=True)
        frequencies_squared = k*k*(c*c*sp.eye(5)+beta/weight*e['divergence'])
        self.assertEqual(frequencies_squared.subs(k, 0), sp.zeros(5))
        self.assertEqual((weight*e['gram']).rank(), 5)

    def test_full_complex_matter_does_not_create_velocity_constraints(self):
        e = full_velocity_structure()
        self.assertEqual(e['hessian'], e['weights']/e['s'])
        self.assertEqual(e['hessian'].rank(), 12)
        self.assertTrue(e['hessian'].det().is_positive)

    def test_transversality_requires_three_independent_differential_constraints(self):
        e = isotropic_vacuum_blocks()
        n = sp.Matrix([0, 0, 1])
        divergence_map = sp.Matrix.hstack(*(tensor*n for tensor in e['basis']))
        self.assertEqual(divergence_map.rank(), 3)
        self.assertEqual(len(divergence_map.nullspace()), 2)

    def test_complex_phase_is_not_local_gauge_symmetry_of_present_matter_action(self):
        p, z, pt, zt, alpha_t, s = sp.symbols('p z pt zt alpha_t s', real=True)
        # Локальный поворот фазы при alpha=0 в данной точке меняет её производные.
        rotated = ((pt-z*alpha_t)**2+(zt+p*alpha_t)**2)/(2*s)
        first = sp.diff(rotated, alpha_t).subs(alpha_t, 0)
        self.assertEqual(sp.simplify(first-(p*zt-z*pt)/s), 0)
        self.assertNotEqual(first, 0)


if __name__ == '__main__':
    unittest.main()
