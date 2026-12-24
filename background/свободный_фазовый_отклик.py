"""Свободный отклик после конечного возбуждения прежней пробной частоты."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BarycentricInterpolator
from scipy.sparse.linalg import splu

from .конечный_источник_тетта import vacuum_charge
from .сравнение_источников_равной_массы import (
    EPSILON, REFERENCE_RADIUS, describe, equal_mass_solutions,
)
from .спектр_связанных_источников import assemble


def window_and_readout(solution, system, location, width, degree):
    """Одна радиальная подготовка; на r=20 она возбуждает сферический слой."""
    free, mesh = system[3:]
    count = mesh.size
    edges = mesh[::degree]
    points, weights = leggauss(degree + 3)
    nodes = -np.cos(np.linspace(0, np.pi, degree + 1))
    interpolation = BarycentricInterpolator(nodes, np.eye(degree+1))
    half = np.diff(edges) / 2
    r = edges[:-1, None] + (1 + points)*half[:, None]
    nu, _, radial, _, _ = solution.sol(r.ravel())
    measure = weights*half[:, None]*r**2*np.exp((nu+radial).reshape(r.shape))
    window = np.exp(-0.5*((r-location)/width)**2) + np.exp(-0.5*((r+location)/width)**2)
    local = (measure*window) @ interpolation(points)
    ids = degree*np.arange(half.size)[:, None] + np.arange(degree+1)
    load = np.zeros(count)
    np.add.at(load, ids.ravel(), local.ravel())
    load /= load.sum()
    element = max(0, np.searchsorted(edges, location)-1)
    value = interpolation((location-edges[element])/half[element]-1)
    reader = np.zeros(count)
    reader[ids[element]] = value
    full = np.zeros((5*count-1, 2))
    full[2*count:3*count, 0] = load
    full[2*count:3*count, 1] = reader
    imag_reader = np.zeros(5*count-1)
    imag_reader[3*count:4*count] = reader
    return full[free, 0], full[free, 1] + 1j*imag_reader[free]


def free_signal(solution, system, zc, location, width, dt, degree=4, duration=48.,
                *, pulse_duration=None):
    """Свободный ход после прежней подготовки или одного непериодического толчка."""
    stiffness, skew, mass = system[:3]
    nuinf = vacuum_charge(solution.x[-1], *solution.y[:2, -1], EPSILON)[1]
    clock_scale = np.exp(nuinf)
    # Начало свободного счёта совпадает с узлом времени для каждого прибора.
    carrier = solution.p[0]/clock_scale
    if pulse_duration is None:
        data = describe(solution, zc)
        omega = data['reference'] * (data['rate'] if location == 0 else 1.)
        preparation = 6*np.pi / omega
        detuning = carrier - omega
    else:
        preparation = pulse_duration
        detuning = 0.
    steps = int(np.ceil(preparation/dt))
    step = preparation/steps
    a = 2*clock_scale/step
    factor = splu((a*a*mass - a*skew - stiffness).tocsc())
    load, reader = window_and_readout(solution, system, location, width, degree)
    state = np.zeros(mass.shape[0])
    velocity = np.zeros_like(state)
    times = np.arange(int(np.ceil(duration/step)) + 1)*step
    record = np.empty(times.size, dtype=complex)
    energy_change = 0.
    energy_at_release = energy_scale = 0.
    for k in range(steps + times.size):
        if k >= steps:
            time = (k - steps)*step
            record[k - steps] = (reader @ state)*np.exp(-1j*carrier*time)
            if (k-steps) % 25 == 0 or k == steps + times.size - 1:
                kinetic = velocity @ (mass @ velocity)
                potential = -state @ (stiffness @ state)
                energy = kinetic + potential
                if k == steps:
                    energy_at_release = energy
                    energy_scale = abs(kinetic) + abs(potential)
                energy_change = max(energy_change, abs(energy-energy_at_release)/energy_scale)
            if k == steps + times.size - 1:
                break
        rhs = stiffness @ state + a*(mass @ velocity)
        if k < steps:
            time = (k + 0.5)*step
            angle = detuning*time
            # Возбуждается только амплитуда. Это сохраняет симметрию фазы
            # и не задаёт направление вращения измеряемому возмущению.
            rhs += np.sin(np.pi*time/preparation)**4 * np.cos(angle)*load
        increment = factor.solve(rhs)
        state += 2*increment
        velocity = 2*a*increment - velocity
    return times, record, energy_change


def cycle_measurements(solution, system, zc, width, dt, marks=(3, 6), degree=4, duration=48.):
    samples = []
    errors = []
    for location in (0, REFERENCE_RADIUS):
        times, signal, drift = free_signal(solution, system, zc, location, width, dt, degree, duration)
        errors.append(drift)
        if np.min(abs(signal)) < 1e-10 * np.max(abs(signal)):
            raise ValueError('Сигнал приближается к узлу, его фаза неразрешима.')
        phase = -np.unwrap(np.angle(signal))
        samples.append((times, (phase-phase[0])/(2*np.pi), abs(signal)/abs(signal[0])))
    t, cycles, amplitude = samples[1]
    center_t, center_cycles, center_amp = samples[0]
    if np.any(np.diff(cycles) <= 0) or np.any(np.diff(center_cycles) <= 0):
        raise ValueError('Фаза разворачивается в интервале сравнения.')
    rows = []
    for mark in marks:
        if mark > cycles[-1]:
            raise ValueError('Запись заканчивается до запрошенного оборота.')
        when = np.interp(mark, cycles, t)
        rows.append((mark, np.interp(when, center_t, center_cycles),
                     np.interp(when, center_t, center_amp), np.interp(when, t, amplitude),
                     max(errors)))
    return np.array(rows)


if __name__ == '__main__':
    pair = equal_mass_solutions(outer=140., inner=.00025, tolerance=2e-8)
    for i, (solution, zc) in enumerate(pair, 1):
        for boundary, elements, degree, dt in [(105, 80, 4, .04), (135, 95, 5, .025),
                                               (135, 140, 5, .016)]:
            system = assemble(solution, boundary, elements, degree)
            for width in (1., 2.):
                marks, duration = ((3, 6, 20), 145.) if i == 1 else ((3, 6), 48.)
                data = cycle_measurements(solution, system, zc, width, dt, marks, degree, duration)
                print(f'Источник {i}, граница {boundary}, элементов {elements},'
                      f' шаг {dt}, ширина {width}', data[:, :2].tolist(),
                      f'дрейф энергии {data[-1,4]:.3g}', flush=True)
