"""Связь при постоянных полном фазовом заряде и частоте опорного отсчёта."""

import argparse
from functools import lru_cache

import numpy as np
from scipy.integrate import quad, solve_bvp
from scipy.optimize import brentq

from .конечный_источник_с_переносом import compact_profile


def charge_profile(x, shape):
    """Степень исходного гладкого профиля, вычисленная без деления на его хвост."""
    if shape == 1.:
        return compact_profile(x, 1.)[:2]
    x = np.asarray(x)
    profile = np.zeros_like(x, dtype=float)
    gradient = profile.copy()
    mask = x < 1.
    radius = x[mask]
    gap = 1-radius**2
    profile[mask] = np.exp(-shape*radius**2/gap)
    gradient[mask] = -2*shape*radius/gap**2*profile[mask]
    return profile, gradient


@lru_cache(maxsize=512)
def charge_normalization(shape=1.):
    integral = quad(lambda x: x*x*float(charge_profile(x, shape)[0])**2, 0., 1.)[0]
    return 4*np.pi*integral


def radial_equation(x, state, radius, charge, frequency, shape, logarithmic):
    """Связь для v=√s либо log(v), в единицах gamma=c=mu=1."""
    profile, gradient = charge_profile(x, shape)
    v, derivative = root_values(state, logarithmic)
    density = charge/(radius**3*charge_normalization(shape))
    source = density/4*(radius**2*frequency*profile**2/v
                        + v*((gradient*v+profile*derivative)**2
                             +radius**2*profile**2*v*v)/frequency)
    if logarithmic:
        derivative = state[1]
        return np.vstack((derivative, source/v-derivative**2))
    return np.vstack((derivative, source))


def root_values(state, logarithmic):
    if logarithmic:
        root = np.exp(state[0])
        return root, root*state[1]
    return state


def profile_report(solution, radius, charge, frequency, shape, logarithmic):
    def fields(x):
        profile, gradient = charge_profile(x, shape)
        v, derivative = root_values(solution.sol(x), logarithmic)
        density_scale = charge/(radius**3*charge_normalization(shape))
        amplitude = np.sqrt(density_scale/frequency)*profile*v
        amplitude_gradient = np.sqrt(density_scale/frequency)*(gradient*v+profile*derivative)/radius
        momentum = np.sqrt(density_scale*frequency)*profile/v
        density = (momentum**2+amplitude_gradient**2+amplitude**2)/2
        return v, density, derivative/radius, amplitude*momentum

    def radial_integral(function, end=1.):
        return 4*np.pi*radius**3*quad(lambda x: x*x*function(fields(x)), 0., end,
                                      epsabs=1e-10, epsrel=1e-9)[0]

    central, surface = root_values(solution.sol([0., 1.]), logarithmic)[0]
    tail = radius*(1-surface)
    far_energy = 8*np.pi*tail
    source_energy = radial_integral(lambda f: f[0]*f[1])
    variational_energy = radial_integral(lambda f: f[0]**2*f[1]+2*f[2]**2)
    variational_energy += 8*np.pi*tail**2/radius
    checked_charge = radial_integral(lambda f: f[3])
    core_charge = None
    if 2*central < surface:
        core_edge = brentq(lambda x: fields(x)[0]-2*central, 0., 1.)
        core_charge = radial_integral(lambda f: f[3], core_edge)
    return dict(radius=radius, shape=shape, central_rate=central**2, surface_rate=surface**2,
                energy=variational_energy, energy_by_source=source_energy,
                energy_by_tail=far_energy, charge=checked_charge,
                surface_rate_bound=(frequency*charge/(2*far_energy))**2,
                radius_bound=charge*frequency/(4*np.pi),
                central_density=fields(0.)[1], core_charge=core_charge,
                equation_residual=float(np.max(solution.rms_residuals)))


def sweep(central_root_rates, *, charge=2., frequency=.5, tolerance=5e-9, logarithmic=False,
          fix_energy_after=None):
    """Продолжение по корню центрального хода с подстройкой радиуса носителя."""
    if charge <= 0 or frequency <= 0:
        raise ValueError("Заряд и частота должны быть положительными.")
    x = np.linspace(0., 1., 501)**2
    singular = np.diag([0., -2.])
    radius = 8.
    shape = 1.
    target_energy = None

    def initial_boundary(left, right):
        v, derivative = root_values(right, logarithmic)
        return (left[1], v+derivative-1)

    solution = solve_bvp(
        lambda x, y: radial_equation(x, y, radius, charge, frequency, shape, logarithmic),
        initial_boundary, x, np.vstack((np.full_like(x, 0. if logarithmic else 1.),
                                        np.zeros_like(x))), S=singular, tol=tolerance,
        max_nodes=60000,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    for center in central_root_rates:
        if not 0 < center < root_values(solution.y[:, 0], logarithmic)[0]:
            raise ValueError("Корень центрального хода должен последовательно уменьшаться.")

        def parameters(p):
            return np.exp(p[0]), 1. if target_energy is None else np.exp(p[1])

        def boundary(left, right, p):
            target = np.log(center) if logarithmic else center
            v, derivative = root_values(right, logarithmic)
            residual = [left[1], left[0]-target, v+derivative-1]
            if target_energy is not None:
                residual.append(8*np.pi*parameters(p)[0]*(1-v)/target_energy-1)
            return residual

        grid = np.unique(np.concatenate((x, solution.x[::3])))
        initial_parameters = [np.log(radius)] if target_energy is None else np.log([radius, shape])
        solution = solve_bvp(
            lambda x, y, p: radial_equation(x, y, parameters(p)[0], charge, frequency,
                                             parameters(p)[1], logarithmic),
            boundary, grid, solution.sol(grid), p=initial_parameters, S=singular,
            tol=tolerance, max_nodes=60000,
        )
        if not solution.success:
            raise RuntimeError(f"Корень хода {center}: {solution.message}")
        if np.min(root_values(solution.y, logarithmic)[0]) <= 0:
            raise ValueError("Связь вышла из области положительного хода.")
        radius, shape = parameters(solution.p)
        row = profile_report(solution, radius, charge, frequency, shape, logarithmic)
        if center == fix_energy_after:
            target_energy = row['energy_by_tail']
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tolerance', type=float, default=5e-9)
    parser.add_argument('--logarithmic', action='store_true')
    parser.add_argument('--min-root', type=float, default=1e-5)
    parser.add_argument('--fixed-energy', action='store_true',
                        help='Сохранять энергию начиная с корня центрального хода 0,03.')
    args = parser.parse_args()
    centers = (.9, .8, .7, .6, .5, .4, .32, .25, .2, .16, .12, .1, .08, .06, .05,
               .04, .03, .02, .015, .01, .008, .006, .004, .003, .002, .001, .0006, .0003,
               .0002, .0001, .00006, .00003, .00002, .00001)
    centers = [center for center in centers if center >= args.min_root]
    for row in sweep(centers, tolerance=args.tolerance, logarithmic=args.logarithmic,
                     fix_energy_after=.03 if args.fixed_energy else None):
        print(row, flush=True)


if __name__ == '__main__':
    main()
