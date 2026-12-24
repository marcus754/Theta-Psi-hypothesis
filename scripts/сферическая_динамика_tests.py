"""Независимые тождества для сферического приведения действия."""
import unittest
import sympy as sp
from сферическая_динамика import equations, homogeneous_source


class SphericalTests(unittest.TestCase):
    def test_acceleration_matrix(self):
        e = equations()
        difference = e['residual'].jacobian(e['acc'])-e['r']**2/e['s']*e['weights']
        self.assertEqual(difference.applyfunc(sp.simplify), sp.zeros(6))

    def test_local_charge_identity(self):
        e = equations()
        p, z = e['q'][4:6]
        identity = (e['time'](e['charge'])+e['space'](e['charge_flux'])
                    -p*e['residual'][5]+z*e['residual'][4])
        self.assertEqual(sp.expand(identity), 0)

    def test_common_radial_principal_operator(self):
        e = equations()
        u, a, b, h, _, _ = e['q']
        c = next(symbol for symbol in e['lagrangian'].free_symbols if symbol.name == 'c')
        radial = e['residual'].jacobian(e['second'])
        mixed = e['residual'].jacobian(e['mixed'])
        expected_radial = -e['r']**2*e['s']*c*c*sp.exp(2*(a+b))*e['weights']
        expected_mixed = -2*e['r']**2*c*h*e['weights']
        self.assertEqual((radial-expected_radial).applyfunc(sp.simplify), sp.zeros(6))
        self.assertEqual((mixed-expected_mixed).applyfunc(sp.simplify), sp.zeros(6))

    def test_local_energy_identity(self):
        e = equations()
        identity = (e['time'](e['energy'])+e['space'](e['energy_flux'])
                    -(e['v'].T*e['residual'])[0])
        self.assertEqual(sp.expand(identity), 0)

    def test_angular_derivatives_of_cartesian_tensor(self):
        # В точке n=(0,0,1): производные вдоль x,y меняют направление n.
        r, b, h = sp.symbols('r b h', positive=True)
        n = sp.Matrix([0, 0, 1])
        norm_x = norm_w = 0
        for tangent in (sp.Matrix([1, 0, 0]), sp.Matrix([0, 1, 0])):
            derivative = b/r*(tangent*n.T+n*tangent.T)
            norm_x += sp.trace(derivative.T*derivative)
            norm_w += (h*tangent/r).dot(h*tangent/r)
        self.assertEqual(sp.simplify(norm_x), 4*b*b/r**2)
        self.assertEqual(sp.simplify(norm_w), 2*h*h/r**2)


class HomogeneousSourceTests(unittest.TestCase):
    def test_homogeneous_rotation_in_full_spherical_equations(self):
        e, h = equations(), homogeneous_source()
        R, omega, s = h['R'], h['Omega'], h['s']
        substitutions = dict(zip(e['q'][1:], [0, 0, 0, R, 0]))
        substitutions.update(zip(e['v'], [0, 0, 0, 0, 0, R*omega]))
        substitutions.update(zip(e['acc'], [0, 0, 0, 0, -R*omega**2, 0]))
        for derivatives in (e['g'], e['mixed'], e['second']):
            substitutions.update(dict.fromkeys(derivatives, 0))
        residual = (e['residual']/e['r']**2).subs(substitutions)
        symbols = {x.name: x for x in h['energy'].free_symbols}
        m, g = symbols['m'], symbols['g']
        matter = m*m*R*R/2+g*R**4/4
        expected = sp.Matrix([
            sp.diff(h['potential'], h['u'])-R*R*omega**2/(2*s)-s*matter,
            0, 0, 0, R*(-omega**2/s+s*(m*m+g*R*R)), 0])
        self.assertEqual((residual-expected).applyfunc(sp.simplify), sp.zeros(6, 1))

    def test_charge_elimination_and_energy(self):
        h = homogeneous_source()
        R, s, n = h['R'], h['s'], h['n']
        symbols = {x.name: x for x in h['energy'].free_symbols}
        m, g = symbols['m'], symbols['g']
        self.assertEqual(sp.simplify(h['rotation']-s*n/R**2), 0)
        expected = n**2/(2*R**2)+m*m*R*R/2+g*R**4/4
        self.assertEqual(sp.simplify(h['matter']-expected), 0)

    def test_both_stationarity_equations(self):
        h = homogeneous_source()
        R, s, n, u = h['R'], h['s'], h['n'], h['u']
        symbols = {x.name: x for x in h['energy'].free_symbols}
        m, g = symbols['m'], symbols['g']
        on_shell = {n**2: m*m*R**4+g*R**6}
        self.assertEqual(sp.simplify(sp.diff(h['energy'], R).subs(on_shell)), 0)
        source = s*(m*m*R*R+sp.Rational(3, 4)*g*R**4)
        residual = sp.diff(h['energy'], u).subs(on_shell)
        self.assertEqual(sp.simplify(residual-sp.diff(h['potential'], u)+source), 0)

    def test_source_and_total_energy_boundary(self):
        h = homogeneous_source()
        s = sp.Symbol('s', positive=True)
        scale = next(x for x in h['potential'].free_symbols if x.name == 'Lambda4')
        source = sp.diff(h['potential'], h['u']).rewrite(sp.exp)
        total = h['potential'].rewrite(sp.exp)+source
        source = sp.simplify(source.subs(h['u'], -sp.log(s)))
        total = sp.simplify(total.subs(h['u'], -sp.log(s)))
        self.assertEqual(sp.limit(s*source, s, 0, dir='+'), scale)
        self.assertEqual(sp.limit(s*total, s, 0, dir='+'), 2*scale)

    def test_fixed_charge_homogeneous_hessian(self):
        h = homogeneous_source()
        R, n, u, s = h['R'], h['n'], h['u'], h['s']
        symbols = {x.name: x for x in h['energy'].free_symbols}
        m, g = symbols['m'], symbols['g']
        on_shell = {n**2: m*m*R**4+g*R**6}
        mixed = sp.diff(h['energy'], u, R).subs(on_shell)
        self.assertEqual(sp.simplify(mixed), 0)
        radial = sp.diff(h['energy'], R, 2).subs(on_shell)
        self.assertEqual(sp.simplify(radial-s*(4*m*m+6*g*R*R)), 0)
        scalar = sp.diff(h['energy'], u, 2)
        self.assertEqual(sp.simplify(scalar-sp.diff(h['potential'], u, 2)
                                     -s*h['matter']), 0)

    def test_equilibrium_density_is_monotone(self):
        u, scale = sp.symbols('u scale', positive=True)
        density_energy = scale*(sp.exp(2*u)-1-2*u*sp.exp(u))
        derivative = 2*scale*sp.exp(u)*(sp.exp(u)-1-u)
        self.assertEqual(sp.simplify(sp.diff(density_energy, u)-derivative), 0)
        self.assertEqual(density_energy.subs(u, 0), 0)


if __name__ == '__main__':
    unittest.main()
