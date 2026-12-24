"""Точные проверки счёта общих событий."""

import unittest

import sympy as sp

from background.фаза_и_событие import (opposite, phase_extensions, reconstruct, tetrahedron,
                                      change_observer, clock, free_action, relative_speed,
                                      invariant_terms, packet_velocity, stationary_wave,
                                      coupled_directions, force_trial,
                                      clock_response, weak_angle, ray_angle, weak_packet, fall_trial,
                                      packet_angle, stress_response)


class EventTests(unittest.TestCase):
    def test_moving_observer(self):
        t, x = opposite(2, 8)
        self.assertEqual((t, x), (5, 3))
        beta = sp.Rational(3, 5)
        gamma = 1/sp.sqrt(1-beta**2)
        right = 2/(gamma*(1-beta))
        left = 8/(gamma*(1+beta))
        self.assertEqual(opposite(right, left), (4, 0))
        self.assertEqual(opposite(right, left), (gamma*(t-beta*x), gamma*(x-beta*t)))
        self.assertEqual(right*left, 16)

    def test_fifth_direction(self):
        directions = tetrahedron()
        slopes = sp.Matrix([4, 6, 8, 10])
        event = reconstruct(directions, slopes)
        self.assertEqual(event[0], sum(slopes)/4)
        self.assertEqual(event[1:, :], -3*directions.T*slopes/4)
        fifth = sp.Matrix([1, 0, 0])
        prediction = event[0]-fifth.dot(event[1:, :])
        self.assertEqual(prediction, 7-2*sp.sqrt(3))
        self.assertNotEqual(prediction, 7)

    def test_shared_events(self):
        directions = tetrahedron()
        ab = sp.Matrix([4, 6, 8, 10])
        bc = sp.Matrix([2, 1, 3, 4])
        self.assertEqual(reconstruct(directions, ab+bc),
                         reconstruct(directions, ab)+reconstruct(directions, bc))

    def test_missing_direction(self):
        directions = tetrahedron()
        directions[3, :] = directions[0, :]
        with self.assertRaises(ValueError):
            reconstruct(directions, [1, 2, 3, 1])

    def test_hessian(self):
        variables, shell, constraint, first, second, weight = phase_extensions()
        energy, _ = variables
        self.assertEqual(sp.hessian(first, variables), sp.zeros(2))
        change = second-first
        self.assertEqual(change.subs(energy, shell), 0)
        for variable in variables:
            self.assertEqual(change.diff(variable).subs(energy, shell), 0)
        gradient = sp.Matrix([constraint.diff(q) for q in variables])
        difference = sp.hessian(change, variables).subs(energy, shell)
        self.assertEqual(difference, (2*weight*gradient*gradient.T).subs(energy, shell))
        self.assertEqual(difference.rank(), 1)


class KinematicsTests(unittest.TestCase):
    def test_speed_without_clock_normalization(self):
        p, q, scale = sp.symbols("p q scale", positive=True)
        u = sp.Symbol("u", real=True)
        beta = relative_speed(p, q)
        moved = change_observer(p, q, u, scale)
        self.assertEqual(sp.factor(relative_speed(*moved)-(beta-u)/(1-u*beta)), 0)
        self.assertEqual(sp.simplify(moved[0]*moved[1]-scale**2*p*q), 0)

    def test_boundaries_and_rest(self):
        u = sp.Rational(3, 5)
        self.assertEqual(change_observer(2, 8, u), (4, 4))
        self.assertEqual(relative_speed(*change_observer(2, 8, -u)), sp.Rational(15, 17))
        for p, q in [(1, 0), (0, 1)]:
            self.assertEqual(relative_speed(*change_observer(p, q, u)), relative_speed(p, q))

    def test_group_and_parity(self):
        u = sp.Rational(3, 5)
        for power in (0, 1, 2):
            def move(pair, speed):
                ratio = sp.sqrt((1+speed)/(1-speed))
                return change_observer(*pair, speed, ratio**power)
            original = (2, 8)
            moved = move(original, u)
            self.assertEqual(move(moved, -u), original)
            self.assertEqual(move(moved, u), move(original, sp.Rational(15, 17)))
            self.assertEqual(move(original[::-1], -u) == moved[::-1], power == 0)

    def test_paths(self):
        direct = clock([(2, 8)])
        self.assertEqual(direct, clock([(1, 4), (1, 4)]))
        self.assertEqual(clock([(1, 1), (1, 7)]), 1+sp.sqrt(7))
        self.assertLess(1+sp.sqrt(7), direct)
        a, b, c, d = sp.symbols("a b c d", positive=True)
        gap = (a+c)*(b+d)-clock([(a, b), (c, d)])**2
        self.assertEqual(sp.expand(gap-(sp.sqrt(a*d)-sp.sqrt(b*c))**2), 0)

    def test_energy_momentum(self):
        t, x, c, scale, energy, momentum = free_action()
        self.assertEqual(sp.cancel(energy**2-c**2*momentum**2), scale**2)
        self.assertEqual(sp.cancel(momentum/energy), x/(c**2*t))
        self.assertEqual(energy.subs(x, 0), scale)


class WaveDynamicsTests(unittest.TestCase):
    def test_only_mixed_second_derivative(self):
        self.assertEqual(invariant_terms(2), [(0, 0), (1, 1)])
        self.assertIn((2, 2), invariant_terms(4))

    def test_plane_wave(self):
        u, v, a, b = sp.symbols("u v alpha beta", positive=True)
        wave = sp.exp(-sp.I*(a*u+b*v))
        self.assertEqual(wave.diff(u, v)+a*b*wave, 0)

    def test_stationary_phase(self):
        u, v, k, scale = sp.symbols("u v kappa scale", positive=True)
        a, b, phase = stationary_wave(u, v, k)
        self.assertEqual(sp.simplify(a*u-b*v), 0)
        self.assertEqual(sp.simplify(phase-2*sp.sqrt(k*u*v)), 0)
        moved = stationary_wave(scale*u, v/scale, k)
        self.assertEqual(moved, (a/scale, scale*b, phase))
        self.assertEqual(stationary_wave(2, 8, 1), (2, sp.S.Half, 8))

    def test_group_velocity_and_mass(self):
        u, v, k, c, a, hbar = sp.symbols("u v kappa c alpha hbar", positive=True)
        root, _, _ = stationary_wave(u, v, k)
        speed = packet_velocity(a, k, c)
        self.assertEqual(sp.cancel(speed.subs(a, root)-c*relative_speed(u, v)), 0)
        p = hbar*(a-k/a)/c
        mass = sp.limit(p/speed, a, sp.sqrt(k))
        self.assertEqual(sp.simplify(mass-2*hbar*sp.sqrt(k)/c**2), 0)


class CoupledDirectionTests(unittest.TestCase):
    def test_gap_and_speed(self):
        p, c, g, hbar, matrix = coupled_directions()
        energy = sp.sqrt((c*p)**2+(hbar*g)**2)
        self.assertEqual(matrix**2, energy**2*sp.eye(2))
        v = sp.Matrix([energy+c*p, hbar*g])
        self.assertEqual((matrix*v-energy*v).applyfunc(sp.expand), sp.zeros(2, 1))
        flow = c*(v[0]**2-v[1]**2)/v.dot(v)
        self.assertEqual(sp.simplify(flow-energy.diff(p)), 0)
        self.assertEqual(sp.simplify(2*v[0]*v[1]/v.dot(v)-hbar*g/energy), 0)
        self.assertEqual(sp.limit(p/flow, p, 0), hbar*g/c**2)

    def test_boosted_components(self):
        p, c, g, hbar, matrix = coupled_directions()
        boost, energy = sp.symbols("a E", positive=True)
        new_e = ((energy+c*p)/boost+boost*(energy-c*p))/2
        new_p = ((energy+c*p)/boost-boost*(energy-c*p))/(2*c)
        transform = sp.diag(1/sp.sqrt(boost), sp.sqrt(boost))
        operator = matrix.subs(p, new_p)-new_e*sp.eye(2)
        self.assertEqual((transform*operator*transform).applyfunc(sp.simplify),
                         matrix-energy*sp.eye(2))

    def test_force_response(self):
        for coupling in (0.5, 1., 2.):
            coarse, _ = force_trial(coupling, 1e-4)
            mass, error = force_trial(coupling, 1e-6)
            self.assertLess(error, 1e-10)
            self.assertLess(abs(mass-coupling), abs(coarse-coupling))
            self.assertLess(abs(mass/coupling-1), 1e-7)

    def test_linear_response(self):
        g, force, c, hbar, t = sp.symbols("g F c hbar T", positive=True)
        z = force*c/(hbar*g)*(t-sp.sin(2*g*t)/(2*g))
        self.assertEqual(sp.simplify(z.diff(t, 2)+4*g*g*z-4*g*c*force*t/hbar), 0)
        self.assertEqual(z.subs(t, 0), 0)
        self.assertEqual(z.diff(t).subs(t, 0), 0)

    def test_uncoupled_combination(self):
        g = sp.Symbol("g", positive=True)
        matrix = g*sp.ones(2)
        self.assertEqual((matrix*matrix.H).eigenvals(), {0: 1, 4*g**2: 1})
        self.assertEqual(matrix*sp.Matrix([1, -1]), sp.zeros(2, 1))


class LightResponseTests(unittest.TestCase):
    def test_local_clock_and_ray(self):
        s, length, t, x, scale = sp.symbols("s L T X a", positive=True)
        pair = sp.Matrix([t-x, t+x])
        transformed = clock_response(s, length)*pair
        self.assertEqual(transformed.applyfunc(sp.expand), sp.Matrix([s*t-length*x, s*t+length*x]))
        self.assertEqual(sp.simplify(transformed[0].subs(x, t*s/length)), 0)
        moved = sp.diag(scale, 1/scale)*transformed
        self.assertEqual(sp.expand(moved[0]*moved[1]), s**2*t**2-length**2*x**2)
        self.assertEqual(clock_response(s, s), s*sp.eye(2))

    def test_equal_weak_response(self):
        u = sp.Symbol("u")
        self.assertEqual(clock_response(1-u, 1+u), sp.Matrix([[1, -u], [-u, 1]]))
        weight, angle = weak_angle()
        self.assertEqual([angle.subs(weight, value) for value in (-1, 0, 1)], [0, 2, 4])

    def test_ray_limit(self):
        for weight, target in ((-1, 0), (0, 2), (1, 4)):
            coarse = ray_angle(weight, 1e-4)/1e-4
            fine = ray_angle(weight, 1e-8)/1e-8
            self.assertLessEqual(abs(fine-target), abs(coarse-target))
            self.assertAlmostEqual(fine, target, places=6)


class MassAndGravityTests(unittest.TestCase):
    def test_rest_response(self):
        (_, p, xi, c, gap), _, _, inertia, source = weak_packet()
        self.assertEqual(inertia, gap/c**2)
        self.assertEqual(sp.simplify(source.subs(p, 0)/c**2-inertia*(1-xi)), 0)

    def test_motion_and_light(self):
        (u, p, xi, c, gap), matrix, energy, _, source = weak_packet()
        vacuum = energy.subs(u, 0)
        beta2 = (c*p/vacuum)**2
        target = vacuum*((1-xi)*(1-beta2)+2*beta2)
        self.assertEqual(sp.simplify(source-target), 0)
        self.assertEqual(sp.simplify((matrix**2-energy**2*sp.eye(2))), sp.zeros(2))
        self.assertEqual(matrix[0, 1].subs(gap, 0), 0)
        self.assertEqual(sp.simplify((source/vacuum).subs(gap, 0)), 2)

    def test_fall_at_multiple_energies(self):
        for gap in (0.5, 1., 2.):
            for xi in (0., .1/gap, .2):
                acceleration, force, energy = fall_trial(gap, xi)
                self.assertAlmostEqual(acceleration, 1-xi, places=8)
                self.assertAlmostEqual(force, gap*(1-xi), places=8)
                self.assertAlmostEqual(energy, 1., places=12)

    def test_frequency_ratio(self):
        u, p, a, c, gap = weak_packet()[0]
        second, b = sp.symbols("C2 xi2", positive=True)
        ratio = (1-u)*gap*(1+a*u)/((1-u)*second*(1+b*u))
        self.assertEqual(sp.simplify(sp.log(ratio).diff(u).subs(u, 0)), a-b)


class DeflectionTests(unittest.TestCase):
    def test_fixed_energy(self):
        u, weight = sp.symbols("u w", real=True)
        beta = sp.Symbol("beta", positive=True)
        p = sp.sqrt(1-(1-beta**2)*(1-u)**2)/(beta*(1-weight*u))
        slope = sp.log(p).diff(u).subs(u, 0)
        self.assertEqual(sp.simplify(slope-beta**-2+1-weight), 0)

    def test_angles(self):
        for beta, mass, both in [(.5, 6, 10), (.8, 1.125, 5.125), (1., 0, 4)]:
            for propagation, target in [(False, mass), (True, both)]:
                for strength in (1e-6, 1e-7):
                    result = packet_angle(beta, strength, propagation)/strength
                    self.assertAlmostEqual(result, target, delta=60*strength)

    def test_light(self):
        self.assertEqual(packet_angle(1., .001, False), 0)
        self.assertAlmostEqual(packet_angle(1., .001, True), ray_angle(1., .001), places=12)


class DoubleResponseTests(unittest.TestCase):
    def test_two_readings(self):
        a, length, f, g = sp.symbols("a L f g", positive=True)
        m = clock_response(a, length)
        self.assertEqual(sp.simplify(m.det()*a/length), a**2)
        for l, b in [(a, 1), (1, a), (1/a, a**2)]:
            self.assertEqual(sp.simplify(a**2/m.det().subs(length, l)), b)
        v = sp.Symbol("v")
        right, left = sp.diag(f, g)*sp.Matrix([1-v, 1+v])
        self.assertEqual(sp.solve(right*left, v), [-1, 1])

    def test_linear_deviation(self):
        u, sigma, e = sp.symbols("u sigma e")
        m = clock_response(1-e*u, 1+e*sigma)
        self.assertEqual(-sp.log(m.det()).diff(e).subs(e, 0), u-sigma)

    def test_sphere(self):
        (r, radius, p0, gamma), pr, pt, f = stress_response()
        self.assertEqual(sp.simplify(pr.diff(r)+2*(pr-pt)/r), 0)
        self.assertEqual(sp.simplify(f.diff(r, 2)+2*f.diff(r)/r+gamma*(pr+2*pt)), 0)
        expected = gamma*p0*radius**2*(1-r**2/radius**2)**4/8
        self.assertEqual(sp.simplify(f-expected), 0)
        for expr in [f, f.diff(r), pr, pt]:
            self.assertEqual(expr.subs(r, radius), 0)
        self.assertEqual(f.diff(r).subs(r, 0), 0)


if __name__ == "__main__":
    unittest.main()
