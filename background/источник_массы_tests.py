"""Проверки условий для безмассовой ветви и обратного смешивания."""

import unittest
import numpy as np
import sympy as sp

from background.источник_массы import (mixing_source, opposite_contractions, radial_sample,
                                        auxiliary_vacuum, linear_growth, vacuum_branches,
                                        neutral_terms, vacuum_coefficient, common_phase_action,
                                        mass_scale, probe_scaling)
from background.скалярная_ветвь_с_полной_массой import stationary_rhs


class MassOriginTests(unittest.TestCase):
    def test_opposite_rays(self):
        self.assertEqual(opposite_contractions(), (0, 0, 0, -2))

    def test_optical_equation(self):
        r, w, v, dv, phi, slope = sp.symbols("r w v dv phi slope", positive=True)
        regular = stationary_rhs(r, (phi, slope, v, dv), [w], mass_frequency=0)
        second = regular[1]-2*slope/r
        y = r*phi
        yx = v**2*(phi+r*slope)
        yxx = v**2*(2*dv*yx/v+v**2*(2*slope+r*second))
        potential = 2*v**3*dv/r
        self.assertEqual(sp.simplify(yxx+(w**2-potential)*y), 0)
        self.assertEqual(sp.simplify(2*yx*yxx+2*w**2*y*yx-2*potential*y*yx), 0)

    def test_tail(self):
        for amplitude in (.05, .1, .4):
            r, v, intensity, energy = radial_sample(amplitude)
            self.assertTrue(np.all(np.diff(v) > 0))
            bound = intensity[0]*np.exp(-(v**2-v[0]**2)/r[0])
            self.assertTrue(np.all(intensity >= bound-1e-10))
            self.assertTrue(np.all(energy[1:]/energy[:-1] > 1.8))
        sample = radial_sample()
        fine = radial_sample(tol=1e-12)
        np.testing.assert_allclose(sample, fine, rtol=2e-7)

    def test_no_linear_coupling(self):
        g, eps, coherence = mixing_source()
        self.assertEqual(g.subs(coherence, 0), 0)
        self.assertEqual(sp.expand(g.subs(eps, 2*eps)-4*g), 0)
        self.assertEqual(sp.diff(eps*g, eps).subs(eps, 0), 0)

    def test_stationary_norm_source(self):
        r, l, g = sp.symbols("R L g", complex=True)
        omega, c = sp.symbols("omega c", positive=True)
        dr = (g*l-omega*r)/(sp.I*c)
        dl = (omega*l-sp.conjugate(g)*r)/(sp.I*c)
        crossterm = sp.conjugate(r)*g*l
        change = sp.conjugate(r)*dr+sp.conjugate(l)*dl
        self.assertEqual(sp.expand(change+sp.conjugate(change)
                         -2*(crossterm-sp.conjugate(crossterm))/(sp.I*c)), 0)


    def test_minimum_gap(self):
        (c, hbar, g, k, shift, offset), matrix = vacuum_branches()
        separation = sp.sqrt((c*k+shift)**2+g**2)
        for branch in (offset+separation, offset-separation):
            self.assertEqual(sp.simplify((matrix-branch*sp.eye(2)).det()), 0)
        inverse_mass = separation.diff(k, 2).subs(k, -shift/c)/hbar
        self.assertEqual(inverse_mass, c**2/(hbar*g))
        self.assertEqual(separation.subs({g: 0, k: -shift/c}), 0)

    def test_vacuum_source(self):
        (b, coupling, background, n), root, energy = auxiliary_vacuum()
        self.assertEqual(energy.subs(n, 0), 0)
        self.assertEqual(root.subs(n, 0), background)
        self.assertEqual(sp.simplify(energy.diff(n)-coupling**2*root**2), 0)
        self.assertEqual(energy.diff(n).subs(background, 0), 0)
        self.assertTrue(energy.diff(n, 2).factor().is_negative)

    def test_eliminated_curvature(self):
        a, b, n = sp.symbols("a b n", real=True)
        fields = sp.Matrix([a, b])
        f = (a+1)**2+2*(b-1)**2
        potential = a*a+b*b+a*b+n*f
        root, = sp.solve([potential.diff(t) for t in fields], (a, b), dict=True)
        direct = potential.subs(root).diff(n, 2)
        gradient = fields.applyfunc(f.diff).subs(root)
        predicted = -gradient.dot(sp.hessian(potential, fields).inv()*gradient)
        self.assertEqual(sp.cancel(direct-predicted), 0)

    def test_growth(self):
        expected = np.sqrt(np.sqrt(5)-2)/2
        rate, amplification = linear_growth()
        self.assertAlmostEqual(rate, expected, places=13)
        self.assertAlmostEqual(amplification, np.exp(10*expected), places=8)
        with self.assertRaises(ValueError):
            linear_growth(q=1.0)


    def test_phase_powers(self):
        from itertools import product
        for order in range(9):
            allowed = [(i, j, k, l) for i, j, k, l in product(range(order+1), repeat=4)
                       if i+j+k+l == order and i-j+k-l == 0 and i+j == k+l]
            self.assertEqual(allowed, neutral_terms(order))
        self.assertEqual(neutral_terms(2), [(0, 1, 1, 0), (1, 0, 0, 1)])

    def test_overlap_at_event(self):
        r, l, alpha, beta, scale = sp.symbols("R L alpha beta a", positive=True)
        right = r*sp.exp(sp.I*alpha)/sp.sqrt(scale)
        left = l*sp.exp(sp.I*beta)*sp.sqrt(scale)
        overlap = sp.conjugate(right)*left
        self.assertEqual(sp.simplify(overlap-r*l*sp.exp(sp.I*(beta-alpha))), 0)
        self.assertEqual(sp.simplify(overlap*sp.conjugate(overlap)), r*r*l*l)

    def test_phase_mass(self):
        variables = sp.symbols("R Rc L Lc")
        r, rc, l, lc = variables
        z, zc = rc*l, r*lc
        hbar, u, v, a, b = sp.symbols("hbar u v a b", real=True)
        g = a+sp.I*b
        for term, target in ((z*zc, 0), ((z+zc)**2/4, 0),
                             ((z+zc)*r*rc, 0), (g*z+sp.conjugate(g)*zc, g)):
            energy = hbar*(term+u*r*rc+v*l*lc)
            mixed = energy.diff(rc, l).subs(dict.fromkeys(variables, 0))/hbar
            self.assertEqual(sp.simplify(mixed-target), 0)
            self.assertEqual(sp.simplify(vacuum_coefficient(energy, variables, hbar)-target), 0)

    def test_regular_vacuum(self):
        variables = sp.symbols("R Rc L Lc")
        r, rc, l, lc = variables
        chi, b, hbar, coupling, background = sp.symbols("chi B hbar g chi0", positive=True)
        energy = b*(chi-background)**2/2+hbar*coupling*chi*(rc*l+r*lc)
        stationary, = sp.solve(energy.diff(chi), chi)
        reduced = energy.subs(chi, stationary)
        result = vacuum_coefficient(reduced, variables, hbar)
        self.assertEqual(result, coupling*background)
        self.assertEqual(result.subs(background, 0), 0)


    def test_action_variations(self):
        params, fields, coefficients, energy, equations, _ = common_phase_action()
        u, v, h, zr, zl = params
        r, rc, l, lc = fields
        c, cc = coefficients
        self.assertEqual(energy.diff(rc, l), c)
        self.assertEqual(energy.diff(lc, r), cc)
        self.assertEqual(equations[0], 2*sp.I*h*zr*r.diff(v)-c*l)
        self.assertEqual(equations[1], 2*sp.I*h*zl*l.diff(u)-cc*r)

    def test_variable_coupling(self):
        params, fields, coefficients, energy, _, result = common_phase_action()
        u, v, h, zr, zl = params
        r, rc, l, lc = fields
        c, cc = coefficients
        mixed = energy.diff(rc, l)*energy.diff(lc, r)
        for field, residual, extra in (
                (r, result[0], 2*sp.I*h*zl*c.diff(u)*l),
                (l, result[1], 2*sp.I*h*zr*cc.diff(v)*r)):
            self.assertEqual(sp.expand(residual+4*h**2*zr*zl*field.diff(u, v)
                                       +mixed*field+extra), 0)

    def test_constant_mass_and_phase_gradient(self):
        params, fields, coefficients, _, _, result = common_phase_action()
        u, v, h, zr, zl = params
        r, _, l, _ = fields
        c, cc = coefficients
        q, amplitude = sp.symbols("q C0", real=True)
        moving = amplitude*sp.exp(sp.I*q*u)
        values = {c: moving, cc: sp.conjugate(moving), zr: 1, zl: 1}
        residual = result[0].subs(values).doit()+4*h**2*r.diff(u, v)+amplitude**2*r
        self.assertEqual(sp.simplify(residual-2*h*q*moving*l), 0)
        self.assertEqual(sp.simplify(residual.subs(q, 0)), 0)


    def test_absolute_mass_scale(self):
        self.assertEqual(mass_scale(), (sp.S.Half, sp.S.Half, -sp.S.Half))
        scale, ratios = probe_scaling()
        self.assertEqual(ratios, (scale, 1, 1, 1, 1))


if __name__ == "__main__":
    unittest.main()
