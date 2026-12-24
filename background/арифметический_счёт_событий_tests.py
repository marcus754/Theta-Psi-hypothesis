"""Проверки фазового счёта при одинаковом заряде и среднем возбуждении."""

import unittest

import sympy as sp

from арифметический_счёт_событий import (charged_clock, coupled_response,
                                            inverse_response, orthogonal_cycle,
                                            phase_action, phase_sources, stationary_phase_response,
                                            phase_motion, fall_or_engine)


class ChargedClockTests(unittest.TestCase):
    def test_feedback(self):
        a, b = [charged_clock(sp.Rational(1, n)) for n in (3, 8)]
        self.assertEqual(a["mean"], b["mean"])
        for clock in (a, b):
            energy, root, total = (clock[key] for key in ("energy", "root", "total"))
            self.assertEqual(sp.simplify(total-root*energy), 0)
            self.assertEqual(sp.simplify(sp.diff(total, energy)-root**2), 0)
            self.assertEqual(clock["limit"], 2)

    def test_orthogonal_readings(self):
        a, b = [charged_clock(sp.Rational(1, n)) for n in (3, 8)]
        for step in (1, 2):
            self.assertEqual(a["overlap"].subs(a["x"], 2*sp.pi*step/3), 0)
        self.assertEqual(sp.minimum(b["overlap"], b["x"], sp.Interval(0, 2*sp.pi)),
                         sp.Rational(1, 2))

    def test_minimum_index(self):
        for count in range(2, 17):
            self.assertEqual(2*orthogonal_cycle(count), count-1)


class InverseTests(unittest.TestCase):
    def test_cubic(self):
        u, k, b, alpha, total, source = inverse_response()
        gap = (total-k*(1-u)).subs(k, source)
        self.assertEqual(sp.factor(gap), b*alpha*u**3/2)
        self.assertEqual(sp.diff(total, u, 2).expand(), (2*k+b*(2-6*alpha*u)).expand())
        for value, expected in [(0, sp.Rational(1, 4)),
                                (sp.Rational(1, 4), ((2*sp.sqrt(10)-5)/3)**2)]:
            equation = sp.diff(total, u).subs({alpha: value, b: 1, k: 1})
            physical = [x for x in sp.solve(equation, u) if 0 < x < 1]
            self.assertEqual(len(physical), 1)
            self.assertEqual(sp.simplify((1-physical[0])**2-expected), 0)
            print("Поправка", value, "ход", float(expected))

    def test_exact_response(self):
        u, k, b, alpha, total, source = inverse_response()
        root = sp.solve(source.subs(alpha, 0)-k, u)[0]
        energy = total.subs({alpha: 0, u: root})
        self.assertEqual(sp.simplify(sp.diff(energy, k)-(1-root)**2), 0)
        self.assertEqual(sp.simplify(1/energy-1/k), 1/b)
        beta = sp.Symbol("beta")
        slope = sp.diff(k*(1-b*k)**beta, k, 2).subs(k, 0)
        self.assertEqual(sp.solve(slope+b, beta), [sp.Rational(1, 2)])

    def test_reciprocity(self):
        x, y = sp.symbols("x y")
        matrix = sp.Matrix([[3, -1], [-1, 2]])
        roots, energy = coupled_response(matrix, [x, y])
        rates = roots.applyfunc(lambda v: v**2)
        response = rates.jacobian([x, y]).applyfunc(sp.cancel)
        self.assertEqual(sp.cancel(energy-roots.dot(sp.Matrix([x, y]))), 0)
        self.assertEqual(response, response.T)
        for rate, source in zip(rates, [x, y]):
            self.assertEqual(sp.cancel(sp.diff(energy, source)-rate), 0)
        measured = response.subs({x: 0, y: 0})
        self.assertEqual(-2*measured.inv(), matrix)
        print("Начальный отклик", measured, "ходы", rates.subs({x: 1, y: 2}))


class PhaseSourceTests(unittest.TestCase):
    def test_action_and_amplitude(self):
        amplitude, frequency, action, energy = phase_action()
        self.assertEqual(sp.simplify(action*frequency-energy), 0)
        self.assertEqual(action.subs(amplitude, 2*amplitude), 4*action)

    def test_tensor_sources(self):
        c, mu, action, k, base, energy, flow, stress = phase_sources()
        self.assertEqual(energy, action*base)
        self.assertEqual(flow, 2*c*action*k)
        group_velocity = k.applyfunc(base.diff)
        self.assertEqual(stress, action*k*group_velocity.T)
        self.assertEqual(stress, stress.T)
        number, hbar = sp.symbols("N hbar", positive=True)
        normalized = (stress/energy).subs(action, number*hbar)
        self.assertFalse(normalized.has(hbar))

    def test_light_and_opposite_waves(self):
        c, mu, action, k, base, energy, flow, stress = phase_sources()
        reverse = dict(zip(k, -k))
        self.assertEqual(flow.xreplace(reverse), -flow)
        self.assertEqual(stress.xreplace(reverse), stress)
        self.assertEqual(sp.simplify((stress.trace()-energy).subs(mu, 0)), 0)
        phase_rate = k.dot(k.applyfunc(base.diff))-base
        self.assertEqual(sp.simplify(phase_rate.subs(mu, 0)), 0)

    def test_response_scale(self):
        scale, action, frequency, rate = stationary_phase_response()
        self.assertEqual(rate.diff(action), -frequency/scale)
        self.assertEqual(sp.simplify(2*(1-rate.subs(scale, 2*scale))-(1-rate)), 0)


class PhaseMotionTests(unittest.TestCase):
    def test_mass_independence(self):
        (s, r, mass, c, gradient, v), energy, acceleration = phase_motion()
        self.assertEqual(sp.simplify(energy**2*(1-v**2/(c*r)**2)-mass**2*s**2), 0)
        self.assertEqual(sp.simplify(acceleration+c**2*r**2*gradient/s), 0)
        self.assertFalse(acceleration.has(mass))

    def test_impact_and_return(self):
        for law in (lambda s: s**2, lambda s: s/(2-sp.sqrt(s))**2):
            for engine in (True, False):
                t, kinetic, beta, error = fall_or_engine(law, engine)
                self.assertLess(error, 1e-10)
                self.assertAlmostEqual(beta, -0.6, places=10)
                self.assertAlmostEqual(kinetic, 0.25, places=10)
                self.assertAlmostEqual(0.8*kinetic, 1-0.8, places=10)
                self.assertAlmostEqual(t, fall_or_engine(law, engine, 1e-13)[0], places=9)


if __name__ == "__main__":
    unittest.main()
