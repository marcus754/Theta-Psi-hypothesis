"""Проверка движения оболочки, связей и границы выхода света."""
from math import sqrt
import unittest

from scipy.integrate import quad
from scipy.optimize import brentq
from сжатие_и_поздний_свет import (
    at_radius, critical_j, critical_radius, last_emission, layer, profiles,
    outside, event_trajectory, paired_phases, optical_interval, shell_state,
    scalar_beta2, scalar_distance, scalar_time, scalar_turn, travel,
)


class ShellTests(unittest.TestCase):
    def test_turn(self):
        self.assertIsNone(scalar_turn(3))
        self.assertAlmostEqual(scalar_beta2(critical_radius, critical_j), 0)
        turn = scalar_turn(4)
        self.assertGreater(turn, critical_radius)
        self.assertAlmostEqual(scalar_beta2(turn, 4), 0)
        self.assertLess(scalar_beta2(turn-0.01, 4), 0)
        self.assertGreater(scalar_beta2(turn+0.01, 4), 0)

    def test_scalar_ray(self):
        for x in (1.04, 1.1, 1.94, 2.5):
            direct = quad(lambda r: 1/sqrt(scalar_beta2(r)), 1, x)[0]
            self.assertAlmostEqual(scalar_distance(x), direct, places=12)
        self.assertGreater(scalar_time(1.001, 1.04), 900)

    def test_energy_and_stationarity(self):
        for name, (factor, slope) in profiles.items():
            previous = float("inf")
            for i in range(1, 1000):
                b = i/1000
                radius, d, beta2, p, light = layer(b, name)
                a = 1-d
                e = sqrt(1+(p*factor(b))**2)
                self.assertLess(radius, previous)
                previous = radius
                self.assertAlmostEqual(d*d*e+radius*(2*a*b-b*b), 1, places=11)
                self.assertAlmostEqual(radius*b-d*e, 0, places=11)
                self.assertAlmostEqual(radius*(a-b)-d*d*e*beta2*slope(b), 0, places=11)
                self.assertAlmostEqual(d*d*p*factor(b)**2/e, -light*sqrt(beta2), places=12)

    def test_canonical_force(self):
        for name in profiles:
            for x in (1.01, 1.1, 1.95, 4, 20):
                h = 1e-5*(x-1)
                b, (_, d, q, _, light) = at_radius(x, name)
                derivative = (at_radius(x+h, name)[1][3]-at_radius(x-h, name)[1][3])/(2*h)
                force = -(2*(1-d)*b-b*b)
                self.assertAlmostEqual(-light*sqrt(q)*derivative, force, places=7)

    def test_last_emission(self):
        root = brentq(lambda x: scalar_distance(x)-1, 1, 3)
        self.assertAlmostEqual(root, 1.94310595, places=7)
        for variant in profiles:
            critical = last_emission(variant)
            self.assertLess(travel(variant, start=critical-0.001), 1)
            self.assertGreater(travel(variant, start=critical+0.001), 1)
            self.assertLess(travel(variant), 0.04/sqrt(0.96))
            self.assertGreater(travel(variant, end=1.001, time=True), 0.64*(1000-25))


    def test_corrected_constraints(self):
        for i in range(1, 1000):
            x = 1000/i
            b, (_, d, q, p, light) = at_radius(x, "А+")
            l = 1-b
            e = sqrt(1+p**2*l**4)
            potential = (1-d)**2-(l-d)**2/d
            self.assertGreater(potential, 0)
            self.assertAlmostEqual(d*d*e+x*potential, 1, places=10)
            self.assertAlmostEqual(2*d*e/x-3+2*d+(l/d)**2, 0, places=10)
            self.assertAlmostEqual(d*d*p*p*l**3/e/x+1-l/d, 0, places=10)
            self.assertAlmostEqual(d*d*p*l**4/e, -light*sqrt(q), places=10)
            self.assertAlmostEqual(outside(x, x, "А+", shell_state(x, "А+"))[1],
                                   light, places=12)

    def test_corrected_limit(self):
        for x in (1.01, 1.001, 1.0001, 1.00001):
            b, (_, d, q, p, light) = at_radius(x, "А+")
            m = (1-b-d)/d
            self.assertLess(abs(m-(sqrt(10)-2)/3), x-1)
            self.assertLess(d*m*m, 0.1*(x-1))
            self.assertLess(1-q, 2*(x-1)**2)
            step = (x-1)*1e-5
            dp = (at_radius(x+step, "А+")[1][3]-at_radius(x-step, "А+")[1][3])/(2*step)
            self.assertAlmostEqual(dp*light*sqrt(q), (1-d)**2-d*m*m, places=5)
        self.assertAlmostEqual(last_emission("А+"), 1.93440748, places=7)
        self.assertLess(travel("А+"), 0.041)

    def test_event_crossing_and_arrival(self):
        for name in ("С", "А", "Б", "А+"):
            hit, detected, ratio = event_trajectory(2.2, name)
            self.assertTrue(1 < detected < hit < 2.2)
            if name == "С":
                distance = scalar_distance(2.2)-scalar_distance(hit)
                flight = quad(lambda z: (1-1/z)**-2, hit, 5)[0]
                self.assertAlmostEqual(scalar_time(detected, hit), flight, places=7)
            else:
                distance = travel(name, start=2.2, end=hit)
            self.assertAlmostEqual(distance, hit, places=9)
            self.assertGreater(ratio, 0)
            self.assertLess(abs(paired_phases(2.2, name)/ratio-1), 1e-6)
            refined = event_trajectory(2.2, name, tol=1e-12)
            self.assertAlmostEqual(ratio, refined[2], places=10)

    def test_late_emission(self):
        for name in ("С", "А", "Б", "А+"):
            self.assertLess(optical_interval(1.04, 1, name), 0.04)
            self.assertIsNone(event_trajectory(1.04, name))
            self.assertIsNone(event_trajectory(1.9, name))

    def test_central_ticks(self):
        for name, target in (("А", 2), ("Б", 0), ("С", 0)):
            def ticks(x):
                beta, s, light, _ = shell_state(x, name)
                return s/(light*beta)
            values = [(x-1)*ticks(x) for x in (1.01, 1.0001, 1.000001)]
            self.assertLess(abs(values[-1]-target), abs(values[0]-target))
            self.assertLess(abs(values[-1]-target), 0.003)


if __name__ == "__main__":
    unittest.main()
