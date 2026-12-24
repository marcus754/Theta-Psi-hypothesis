"""Стационарные часы в ОТО при перенесённых профилях и у свободного скаляра."""

from functools import lru_cache

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from . import конечный_источник_тетта as source
from .сравнение_источников_равной_массы import (
    EPSILON, REFERENCE_RADIUS, XI, describe, equal_mass_solutions,
)


def matter_profiles(solution, radius):
    """Плотность и радиальное давление минимальной материальной части действия."""
    # Первая точка лежит в регулярном центре; там z'=0,
    # а ошибки замены z(0), ν(0) значениями на внутренней границе порядка r_in².
    nu, _, radial, z, dz = solution.sol(np.maximum(radius, solution.x[0]))
    dz[0] = 0.
    kinetic = (solution.p[0] * np.exp(-nu) * z)**2 + (np.exp(-radial) * dz)**2
    return (kinetic + z**2) / 2, (kinetic - z**2) / 2


def einstein_rate(radius, density, pressure, mass, reference_index):
    """Интегрирует сферические уравнения ОТО при заданной форме ρ и p_r."""
    primitive = CubicSpline(radius, radius**2 * density).antiderivative()
    mass_integral = primitive(radius) - primitive(0.)
    scale = mass / mass_integral[-1]
    enclosed = scale * mass_integral
    r = radius[1:]
    gap = r - 2 * enclosed[1:]
    if np.any(gap <= 0):
        raise ValueError('Для такого распределения нет выбранной статической области.')
    gradient = np.zeros_like(radius)
    gradient[1:] = (enclosed[1:] + scale * r**3 * pressure[1:]) / (r * gap)
    region = slice(0, reference_index + 1)
    return np.exp(-simpson(gradient[region], x=radius[region])), scale


def transferred_rate(solution, target_mass, intervals):
    inner = np.linspace(0., REFERENCE_RADIUS, intervals + 1)
    outer = np.linspace(REFERENCE_RADIUS, solution.x[-1], intervals + 1)
    radius = np.r_[inner, outer[1:]]
    density, pressure = matter_profiles(solution, radius)
    return einstein_rate(radius, density, pressure, target_mass, intervals)


def scalar_stars(target_mass, outer, inner, tolerance):
    """Два безузловых решения Эйнштейна — Клейна — Гордона той же массы."""
    def solve(zc, previous=None):
        solution = source.solve(zc, 0., 0., outer, tolerance, previous, inner)
        if not solution.success:
            raise RuntimeError(solution.message)
        return solution

    seed = solve(0.4)
    for bracket, previous in [((0.30, 0.40), seed), ((0.75, 0.85), solve(0.65, seed))]:
        @lru_cache(maxsize=None)
        def candidate(zc):
            return solve(zc, previous)

        def mass_error(zc):
            solution = candidate(zc)
            return source.vacuum_charge(outer, *solution.y[:2, -1], 0.)[0] - target_mass

        zc = brentq(mass_error, *bracket, xtol=2e-12)
        yield candidate(zc), zc


def comparison(outer=140., inner=0.00025, tolerance=2e-8, intervals=4000):
    pair = equal_mass_solutions(outer, inner, tolerance)
    target = source.summary(pair[0][0], XI, EPSILON)['aL']
    rows = []
    for theta_state, gr_state in zip(pair, scalar_stars(target, outer, inner, tolerance)):
        theta, z_theta = theta_state
        star, z_gr = gr_state
        theta_rate = describe(theta, z_theta)['rate']
        profile_rate, scale = transferred_rate(theta, target, intervals)
        gr_data = source.summary(star, 0., 0.)
        # Центральный предел ν = ν_c + A r²/2. Смена нормировки t сокращается.
        curvature, _, _ = source.center(star.y[0, 0], z_gr, star.p[0], 0., 0.)
        nu_center = star.y[0, 0] - curvature * star.x[0]**2 / 2
        gr_rate = np.exp(nu_center - star.sol(REFERENCE_RADIUS)[0])
        radius = brentq(lambda r: star.sol(r)[3] - z_gr / 2, inner, outer)
        # Для собственного источника ОТО интегрирование профилей должно
        # вернуть ту же частоту и коэффициент 4πG=1/4 в единицах действия.
        rebuilt, gr_scale = transferred_rate(star, gr_data['aL'], intervals)
        rows.append(dict(theta=theta_rate, profile=profile_rate, scale=scale, gr=gr_rate,
                         gr_zc=z_gr, gr_radius=radius, gr_mass=gr_data['aL'],
                         target=target, gr_check=abs(rebuilt - gr_rate), gr_scale=gr_scale))
    return rows


if __name__ == '__main__':
    for settings in (dict(outer=100., inner=0.0005, tolerance=2e-7, intervals=2000), {}):
        first, second = comparison(**settings)
        for name in first:
            print(f'{name:12s} {first[name]:.12g} {second[name]:.12g}')
        for name in ('theta', 'profile', 'gr'):
            print(f"Отношение ({name}) {second[name] / first[name]:.12g}")
