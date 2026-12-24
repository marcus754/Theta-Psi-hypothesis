"""Точные проверки на искусственных отсчётах."""

import unittest

import sympy as sp

from background.восстановление_тетты import clock_form, constraints, reflection, square


class PhaseTests(unittest.TestCase):
    def setUp(self):
        self.u = sp.ones(4, 1)
        self.e = sp.eye(4).columnspace()
        self.waves = self.e + list(map(sp.Matrix, [
            [-1, 0, 2, 2], [-1, 2, 0, 2], [-1, 2, 2, 0],
            [0, -1, 2, 2], [0, 2, -1, 2],
        ]))
        self.pairs = [(k, self.u-2*k) for k in self.e]
        self.q = clock_form(self.waves, self.u)

    def test_clock(self):
        self.assertEqual(self.q, (sp.ones(4)-3*sp.eye(4))/4)
        self.assertEqual(square(self.q, sp.Matrix([4, 4, 6, 6])), 22)
        self.assertEqual(square(self.q, self.u), 1)

    def test_tenth(self):
        x = sp.Symbol('x')
        last = sp.Matrix([1, 1, 1, x])
        self.assertEqual(sp.solve(square(self.q.inv(), last), x), [-1])
        for value, rank in [(-1, 9), (sp.Rational(-9, 10), 10)]:
            data = self.waves + [last.subs(x, value)]
            self.assertEqual(constraints(data).rank(), rank)
        with self.assertRaisesRegex(ValueError, "исключена"):
            clock_form(data, self.u)

    def test_incomplete(self):
        with self.assertRaisesRegex(ValueError, "Недостаточно"):
            clock_form(self.waves[:-1], self.u)
        with self.assertRaisesRegex(ValueError, "знаки"):
            clock_form(self.waves, self.e[0])
        with self.assertRaisesRegex(ValueError, "оси"):
            reflection(self.q, self.pairs[:1])

    def test_partner(self):
        theta, r = reflection(self.q, self.pairs[:2])
        self.assertEqual(theta, (6*sp.eye(4)-sp.ones(4))/8)
        self.assertTrue(theta.is_positive_definite)
        self.assertEqual(r*r, sp.eye(4))
        self.assertEqual(r.T*self.q.inv()*r, self.q.inv())
        for k, partner in self.pairs:
            self.assertEqual(2*r*k, partner)
        self.assertEqual(reflection(self.q, self.pairs), (theta, r))

    def test_wrong_pair_same_waves(self):
        wrong = [(self.e[i], self.pairs[5-i][1]) for i in [2, 3]]
        for k, partner in wrong:
            self.assertEqual(square(self.q.inv(), partner), 0)
        with self.assertRaisesRegex(ValueError, "оси"):
            reflection(self.q, self.pairs[:2]+wrong)

    def test_change_of_variables_and_units(self):
        c = sp.Matrix([[2, 1, 0, 0], [0, 3, 1, 0], [0, 0, 4, 1], [0, 0, 0, 5]])
        data = [i*c.T*k for i, k in enumerate(self.waves, 1)]
        q = clock_form(data, c.inv()*self.u)
        self.assertEqual(q, c.T*self.q*c)
        pairs = [(3*c.T*k, 7*c.T*p) for k, p in self.pairs[:2]]
        theta, r = reflection(q, pairs)
        self.assertEqual(theta, c.T*reflection(self.q, self.pairs)[0]*c)
        self.assertEqual(2*r*c.T*self.e[2], c.T*self.pairs[2][1])


class MassTests(unittest.TestCase):
    def test_flows(self):
        t = sp.Symbol("t", positive=True)
        energy, cp = (t+1/t)/2, (t-1/t)/2
        self.assertEqual(sp.simplify((energy-cp)*t), 1)
        self.assertEqual(sp.simplify(energy+cp), t)
        self.assertEqual(sp.simplify((t**2-1)/(t**2+1)-cp/energy), 0)
        self.assertEqual((energy.subs(t, 2), cp.subs(t, 2)),
                         (sp.Rational(5, 4), sp.Rational(3, 4)))

    def test_directions(self):
        from background.восстановление_тетты import mixing_matrices, wave_equation

        p = sp.symbols("x y z", real=True)
        m = sp.Symbol("M", positive=True)
        k = -wave_equation(0, p, m)
        self.assertEqual((k*k).expand(), (m*m+sum(x*x for x in p))*sp.eye(4))
        axes, f = mixing_matrices()
        for a in axes:
            self.assertEqual(f*(sp.eye(4)+a)*f, sp.eye(4)-a)

    def test_continuous_change(self):
        from background.восстановление_тетты import amplitude_change, wave_equation

        b = sp.Symbol("b", positive=True)
        e, x, y, z, m = sp.symbols("E x y z M")
        s = amplitude_change(b)
        h, j = (b**2+b**-2)/2, (b**2-b**-2)/2
        before = wave_equation(e, (x, y, z), m)
        after = wave_equation(h*e-j*x, (h*x-j*e, y, z), m)
        self.assertEqual((s*before*s-after).expand(), sp.zeros(4))
        self.assertEqual(sp.simplify(s.det()), 1)

    def test_different_partners(self):
        q = sp.diag(1, -1, -1, -1)
        k = sp.Matrix([1, 0, 1, 0])
        partners = []
        for n in [sp.eye(4)[:, 0], sp.Matrix([5, -3, 0, 0])/4]:
            self.assertEqual(square(q, n), 1)
            r = 2*n*n.T*q-sp.eye(4)
            partner = r*k
            self.assertEqual(square(q, partner), 0)
            partners.append(partner)
            other = sp.Matrix([1, 0, 0, 1])
            self.assertEqual(reflection(q, [(k, partner), (other, r*other)])[1], r)
        self.assertEqual(partners, [sp.Matrix([1, 0, -1, 0]),
                                    sp.Matrix([17, -15, -8, 0])/8])
        self.assertEqual(sp.Matrix.hstack(*partners).rank(), 2)
