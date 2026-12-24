"""Два стационарных решения одного действия при общей граничной энергии."""

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from . import конечный_источник_тетта as source
from .характеристики_конечного_источника import local_clock_trial


XI = 0.1
EPSILON = 1e-8
REFERENCE_RADIUS = 20.
INTERIOR_RADIUS = 2.


def describe(solution, zc):
    """Центральный предел, радиус половины амплитуды и пробные фазовые часы."""
    data = source.summary(solution, XI, EPSILON)
    edge = solution.x[0]
    nu_edge = solution.y[0, 0]
    omega = solution.p[0]
    curvature, _, _ = source.center(nu_edge, zc, omega, XI, EPSILON)
    nu_center = nu_edge - curvature * edge**2 / 2
    curvature, radial, amplitude = source.center(nu_center, zc, omega, XI, EPSILON)
    lapse = np.exp(nu_center - data['nuinf'])
    mass_squared = 1 - XI * (12 * radial - 6 * curvature)
    # Независимый предел из радиального уравнения амплитуды Ψ.
    amplitude_check = omega**2 * np.exp(-2 * nu_center) + 3 * amplitude / zc

    radius = np.array([REFERENCE_RADIUS])
    values = solution.sol(radius)
    derivatives = source.equations(radius, values, omega, XI, EPSILON)
    ref_squared = local_clock_trial(radius, values, derivatives, omega, XI, EPSILON)[0]
    if min(mass_squared, ref_squared) <= 0:
        raise ValueError('Нет положительной пробной покойной частоты.')
    reference = np.exp(values[0, 0] - data['nuinf']) * np.sqrt(ref_squared)
    rate = lapse * np.sqrt(mass_squared) / reference
    half_radius = brentq(lambda r: solution.sol(r)[3] - zc / 2, edge, solution.x[-1])
    nu, _, radial_log, _, _ = solution.sol(INTERIOR_RADIUS)
    return dict(zc=zc, energy=data['energy'], charge=data['charge'], omega=data['omega'],
                half_radius=half_radius, lapse=lapse, theta_00=lapse**2,
                theta_00_interior=np.exp(2 * (nu - data['nuinf'])),
                theta_rr_interior=np.exp(2 * radial_log),
                mu_squared=mass_squared, clock_check=abs(amplitude_check - mass_squared),
                reference=reference, rate=rate, constraint=data['boundary_defect'],
                residual=data['ode_defect'])


def equal_mass_solutions(outer=100., inner=0.0005, tolerance=2e-7, *,
                         xi=XI, epsilon=EPSILON, bracket=(0.75, 0.80)):
    """Фиксируем z₁(0)=0.4 и ищем z₂(0) на убывающем участке энергии."""
    def solve(zc, previous=None):
        solution = source.solve(zc, xi, epsilon, outer, tolerance, previous, inner)
        if not solution.success:
            raise RuntimeError(solution.message)
        return solution

    first = solve(0.4)
    target_energy = source.summary(first, xi, epsilon)['energy']
    seed = solve(0.7, solve(0.55, first))

    @lru_cache(maxsize=None)
    def second(zc):
        return solve(zc, seed)

    def energy_difference(zc):
        return source.summary(second(zc), xi, epsilon)['energy'] - target_energy

    z_match = brentq(energy_difference, *bracket, xtol=2e-12)
    return (first, 0.4), (second(z_match), z_match)


def equal_mass_pair(outer=100., inner=0.0005, tolerance=2e-7):
    return tuple(describe(solution, zc) for solution, zc in
                 equal_mass_solutions(outer, inner, tolerance))


if __name__ == '__main__':
    for settings in ({}, dict(outer=140., inner=0.00025, tolerance=2e-8)):
        first, second = equal_mass_pair(**settings)
        for name in first:
            print(f'{name:16s} {first[name]:.12g} {second[name]:.12g}')
        print(f"Отношение пробных ходов {second['rate'] / first['rate']:.12g}")
