"""Независимые проверки переноса энергетической связи на разные импульсы."""

import unittest

import sympy as sp

from восстановление_отклика_тетта import (
    component_difference, mixture_solution,
    a, background_pair, light_pair_direct,
    B, K, b, bound_derivative, curvature, exact_extension, stationary_trial, wave_stress, x, z,
    successive_rates, finite_energy_ratio, phase_clock, reciprocal_clock, cavity, moving_response, streams,
)


class TensorResponseTests(unittest.TestCase):
    def test_wave(self):
        ratio, expected = wave_stress()
        self.assertEqual(sp.cancel(ratio-expected), 0)

    def test_energy_derivative(self):
        f, _ = exact_extension()
        rate = f**2
        cold_root = 1/(1+x)
        self.assertEqual(sp.cancel(rate-f-x*rate.diff(x)/(2*cold_root)), 0)
        self.assertEqual(sp.expand(rate.diff(x).subs(x, 0)), -2*(1+z))
        self.assertEqual(f.subs({x: 1, z: 1}), 0)
        self.assertEqual(rate.subs({x: 1, z: 0}), sp.Rational(1, 4))

    def test_dispersion(self):
        f, gap = exact_extension()
        self.assertEqual(sp.simplify(gap.diff(x, 2).subs(x, 0)/2-6*z*(1-z)), 0)
        point = {x: sp.S.Half, z: sp.S.Half}
        self.assertEqual(f.subs(point)**2, sp.Rational(1, 4))
        self.assertEqual((gap+f**4).subs(point), sp.Rational(17, 162))

    def test_common_weak_response(self):
        target = 2/B*sp.Matrix([[1, 1+z, 0], [1, 1, 0], [0, 0, -1]])
        for profile in ((1-b)**2, (1+b)**-2):
            response, total, _ = stationary_trial(profile)
            self.assertEqual((response-target).applyfunc(sp.cancel), sp.zeros(3))
            self.assertEqual(sp.cancel(total.diff(K)-(1+K/B)**-2), 0)

    def test_sum_bound(self):
        f = sp.Function("f")(x)
        gap, slope = bound_derivative(f)
        self.assertEqual(sp.cancel(gap+x**2*slope), 0)
        for factor, root, expected in (
                ((1-b)**2, (1+x)**-2, -x**2/(1+x)**2),
                ((1+b)**-2, (1+2*x)**-1, -2*x**2/(1+2*x)**2)):
            _, _, light = stationary_trial(factor)
            self.assertEqual(sp.cancel(root**2-light), 0)
            self.assertEqual(sp.cancel(bound_derivative(root)[0]-expected), 0)

    def test_strong_response(self):
        for factor, value, coefficient in (
                ((1-b)**2, sp.Rational(1, 16), 1),
                ((1+b)**-2, sp.Rational(1, 9), sp.Rational(3, 2))):
            _, _, light = stationary_trial(factor)
            self.assertEqual(light.subs(x, 1), value)
            self.assertEqual(curvature(light), [1, -2, coefficient])

    def test_phase_clock(self):
        residual, speed_squared, rate, s = phase_clock()
        self.assertEqual(residual, 0)
        self.assertEqual(speed_squared, 1-s**2)
        self.assertEqual(rate, s**2)

    def test_reciprocal_clock(self):
        for factor, coefficient in (((1-b)**2, 1), ((1+b)**-2, sp.Rational(3, 2))):
            s, light, ratio, normalized = reciprocal_clock(factor)
            self.assertEqual(sp.simplify(ratio-light.diff(s)), 0)
            self.assertEqual(ratio.diff(s).subs(s, 1)/2, coefficient)
            self.assertEqual(1+normalized.diff(s).subs(s, 1)/2, coefficient)

    def test_continuous_family(self):
        coefficient = sp.Symbol("C")
        factor = (1-b)**2*sp.exp((coefficient-1)*(2*b-b**2)**2)
        s, light, ratio, _ = reciprocal_clock(factor)
        self.assertEqual(sp.simplify(light-s**2*sp.exp((coefficient-1)*(1-s)**2)), 0)
        self.assertEqual(sp.simplify(ratio.diff(s).subs(s, 1)/2-coefficient), 0)

    def test_equal_total_energy(self):
        for factor, target in (((1-b)**2, 2), ((1+b)**-2, 4/3)):
            coarse = finite_energy_ratio(factor, "1e-5")
            fine = finite_energy_ratio(factor, "1e-10")
            self.assertLess(abs(fine-target), abs(coarse-target))
            self.assertAlmostEqual(fine, target, places=8)

    def test_moving_energy(self):
        ratio, t, total, kinetic = moving_response()
        self.assertEqual(sp.expand(total-1-(1-t**2)*(ratio-1)), 0)
        self.assertEqual(sp.expand(kinetic-1-(1+t)*(ratio-1)), 0)
        for value, whole, gain in [(2, 34, 14), (sp.Rational(4, 3), 28, 8)]:
            point = {ratio: value, t: sp.Rational(4, 5)}
            self.assertEqual(total.subs(point), sp.Rational(whole, 25))
            self.assertEqual(kinetic.subs(point), sp.Rational(gain, 5))

    def test_flux_reversal(self):
        self.assertEqual(streams(1, 1), sp.Matrix([2, 1, -2]))
        self.assertEqual(streams(1, -1), sp.Matrix([2, 1, 2]))
        self.assertEqual(streams(1, 0), sp.Matrix([2, 1, 0]))
        self.assertEqual(streams(0, 0), sp.Matrix([1, 1, 0]))

    def test_wall(self):
        radius, position, w, inner, outer = cavity()
        self.assertEqual(outer, 1)
        self.assertEqual(sp.simplify(inner.subs(position, radius)), 1)
        self.assertEqual(sp.simplify(inner.subs(position, 0)-1-w/3), 0)
        expected = 1+w*(radius**2-position**2)/(3*radius**2-position**2)
        self.assertEqual(sp.cancel(inner-expected), 0)

    def test_cavity_quadrature(self):
        import mpmath as mp

        radius, position, w, inner, outer = cavity()
        for r in (0.0, 0.3, 0.8, 1.0, 2.0):
            points = [0, r, 1] if 0 < r < 1 else [0, 1]
            bulk = mp.quad(lambda l: l**2/max(l, r) if l else 0, points)
            for weight in (1, 0.36, 1.8):
                value = 1+weight-weight/(3*max(1, r)*bulk)
                formula = inner if r < 1 else outer
                result = formula.subs({radius: 1, position: r, w: weight})
                self.assertAlmostEqual(float(value), float(result), places=12)


    def test_successive_rates(self):
        for factor, expected, mixed in (
                ((1-b)**2, (sp.Rational(1, 16), sp.Rational(1, 16)), 0),
                ((1+b)**-2, (sp.Rational(1, 9), sp.Rational(9, 49)), 1)):
            s, q, law, step, defect = successive_rates(factor)
            point = {s: sp.Rational(1, 4), q: sp.Rational(1, 4)}
            self.assertEqual((law.subs(point), step.subs(point)), expected)
            self.assertEqual(defect.subs(point), expected[1]/expected[0])
            self.assertEqual(sp.diff(defect, s, q).subs({s: 1, q: 1}), mixed)
            self.assertEqual(law.diff(s).subs(s, 1), 2)
            if not mixed:
                self.assertEqual(sp.simplify(defect-1), 0)


    def test_local_frequency(self):
        s, c, k, mu = sp.symbols("s c k mu", positive=True)
        for factor in ((1-b)**2, (1+b)**-2):
            _, _, light = stationary_trial(factor)
            r = light.subs(x, 1/sp.sqrt(s)-1)
            energy2 = s**2*mu**2+c**2*r**2*(k*s/r)**2
            self.assertEqual(sp.simplify(energy2/s**2-mu**2-c**2*k**2), 0)

    def test_pair_constraint(self):
        (weight, first, second, correction), result, target = background_pair()
        gap = sp.factor((result-target).subs(correction, 0)/(first*second))
        self.assertEqual(sp.expand(-2*gap), 2*x*weight**2-weight+1)
        self.assertEqual(sp.discriminant(-2*gap, weight), 1-8*x)
        solution = sp.solve((result-target).subs(weight, 1), correction)
        self.assertEqual(solution, [-x])

    def test_direct_second_variation(self):
        original = 2*a*b-b**2
        modified = a**2-(a-b)**2/(1-a)
        for term in (modified-original, (modified-original).diff(a),
                     (modified-original).diff(b)):
            self.assertEqual(sp.simplify(term.subs(b, a)), 0)
        old, _ = light_pair_direct(original)
        new, determinant = light_pair_direct(modified)
        self.assertEqual(old, sp.Matrix([[1, 2], [2, 3-x]]))
        self.assertEqual(new, sp.Matrix([[1, 2], [2, 3]]))
        self.assertEqual(determinant, -4*(1+x)**2)


    def test_component_formula(self):
        weight = sp.Symbol("w", positive=True)
        m = component_difference(a, weight)
        self.assertEqual(sp.simplify(m*(1+m)-weight*(a-m-m**2/2)), 0)
        self.assertEqual(sp.simplify(component_difference(1, 1)-(sp.sqrt(10)-2)/3), 0)
        self.assertEqual(component_difference(a, 0), 0)

    def test_stationary_mixtures(self):
        groups = [(1, 1, 0), (2, 1, 3), (3, 2, 5), (4, 0, 1)]
        local = sum(n*sp.sqrt(mass**2+cp**2*(1-b)**4) for n, mass, cp in groups)
        amplitude = sp.Symbol("N")
        h = (1-a)**2*amplitude*local+a**2-(a-b)**2/(1-a)
        evaluate = sp.lambdify((a, b, amplitude), (h, h.diff(a), h.diff(b)), "math")
        for index in range(1, 100):
            temporal = index/100
            spatial, weight, scale = mixture_solution(temporal, groups)
            value, da, db = evaluate(temporal, spatial, scale)
            self.assertAlmostEqual(da, 0, places=10)
            self.assertAlmostEqual(db, 0, places=10)
            relative = float(component_difference(temporal, weight))
            self.assertAlmostEqual(temporal-spatial, (1-temporal)*relative, places=12)
            expected = 1-(1-temporal)*(1+relative+1.5*relative**2)
            self.assertAlmostEqual(value, expected, places=12)

    def test_single_variable_rank(self):
        u, slope, curvature = sp.symbols("u slope curvature", nonzero=True)
        vector = sp.Matrix([u, slope])
        reduced = -vector*vector.T/curvature
        self.assertEqual(reduced.det(), 0)
        actual, _ = light_pair_direct(a**2-(a-b)**2/(1-a))
        self.assertEqual(actual.det(), -1)


if __name__ == "__main__":
    unittest.main()
