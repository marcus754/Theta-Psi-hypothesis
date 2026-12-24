"""Вариации и согласованность общего слабого отклика Θ."""

import unittest

import sympy as sp

from background.линейная_пространственно_направленная_связь import (
    phase_sensitivity, cold_pair_response,
    boost_constraints, finite_boost, mutual_response, transverse_source,
    deformation_invariant, energy_flow_compatibility,
    spherical_equations, static_correspondence,
)


class LinearSpatialDirectionalTests(unittest.TestCase):
    def test_longitudinal_constraint_selects_trace_weight(self):
        result = deformation_invariant()
        self.assertEqual(result["trace_weight"], 1)
        self.assertEqual(result["longitudinal_coefficient"], 0)
        gamma = next(iter(result["temporal_coefficient"].free_symbols))
        self.assertEqual(result["temporal_coefficient"], -3/(2*gamma))
        self.assertEqual(result["transverse_coefficient"], 1/(2*gamma))

    def test_joint_equations_are_variations_of_one_action(self):
        result = spherical_equations()
        self.assertEqual(result["residuals"], [0, 0, 0])
        self.assertEqual(result["flow_spatial_second_derivative"], 0)

    def test_energy_and_flow_sources_obey_same_continuity_equation(self):
        self.assertEqual(energy_flow_compatibility(), 0)

    def test_temporal_and_spatial_response_give_full_light_angle(self):
        impact, mass, gravity, c = sp.symbols("b M G c", positive=True)
        self.assertEqual(static_correspondence(), 4*gravity*mass/(impact*c**2))


    def test_boost_constraints(self):
        a, values = boost_constraints()
        self.assertEqual(values, (-2-2*a, 1+a, -a))

    def test_common_motion(self):
        cold = sp.diag(1, 0, 0, 0)
        matrix = finite_boost(1, sp.Rational(3, 5))
        moving = matrix*cold*matrix.T
        self.assertEqual(mutual_response(moving, moving, (1, -4, 0, 0)),
                         sp.Rational(175, 256))
        self.assertEqual(mutual_response(moving, moving), 1)
        self.assertEqual(mutual_response(cold, moving), sp.Rational(17, 8))

    def test_two_nonparallel_boosts(self):
        first, second = transverse_source("p"), transverse_source("q")
        transform = finite_boost(2, -sp.Rational(5, 13))*finite_boost(1, sp.Rational(3, 5))
        moved = mutual_response(transform*first*transform.T, transform*second*transform.T)
        self.assertEqual(moved, mutual_response(first, second))
        position = sp.Matrix(sp.symbols("X0:4"))
        phase = sp.Matrix(sp.symbols("k0:4"))
        self.assertEqual(sp.expand((transform*position).dot(transform.inv().T*phase)
                                   -position.dot(phase)), 0)

    def test_light(self):
        ray = sp.Matrix([1, 1, 0, 0])
        for x, y, expected in ((1, 0, 0), (0, 1, 2), (-1, 0, 8)):
            other = sp.Matrix([1, x, y, 0])
            self.assertEqual(mutual_response(ray*ray.T, other*other.T), expected)

    def test_previous_operator(self):
        from scripts.линейные_связи_тетты import operator_data

        data = operator_data()
        eta = data["eta"]
        first, second = transverse_source("p"), transverse_source("q")
        lowered = eta*first*eta
        response = 2*lowered-eta*(eta*first).trace()
        self.assertEqual(sp.expand((response*second).trace()), mutual_response(first, second))
        k = sp.Symbol("k", positive=True)
        values = dict(zip(data["k"], (0, 0, 0, k)))
        for i in range(4):
            for j in range(i, 4):
                values[data["h"][i, j]] = response[i, j]
        residual = data["operator"].subs(values)-2*k**2*lowered
        self.assertEqual(residual.applyfunc(sp.expand), sp.zeros(4))


    def test_clock_and_mutual_action(self):
        n, beta, (path, local, impulse) = phase_sensitivity()
        weight = sp.Symbol("A")
        tensor = cold_pair_response(beta, weight)
        self.assertEqual(sp.cancel(path.subs(n, 1+weight)-tensor), 0)
        self.assertEqual(sp.cancel(tensor.subs(weight, -1)), 1)
        self.assertEqual(local, 1)
        self.assertEqual(sp.expand(impulse-1+(n-1)*beta**2), 0)
        self.assertEqual(sp.solve(path-(2/(1-beta**2)-1), n), [2])

    def test_two_light_laws(self):
        n, beta, rates = phase_sensitivity()
        s = sp.Symbol("s", positive=True)
        for light, expected in [(s**2, sp.Rational(17, 8)),
                                (s/(2-sp.sqrt(s))**2, sp.Rational(7, 4))]:
            slope = sp.factor(s*light.diff(s)/light)
            weak = {n: slope.subs(s, 1), beta: sp.Rational(3, 5)}
            self.assertEqual([rate.subs(weak) for rate in rates],
                             [sp.Rational(17, 8), 1, sp.Rational(16, 25)])
            point = sp.Rational(1, 4)
            speed = light.subs(s, point)*sp.Rational(3, 5)
            phase = s*sp.sqrt(1-(speed/light)**2)
            self.assertEqual((s*phase.diff(s)/phase).subs(s, point), expected)


if __name__ == "__main__":
    unittest.main()
