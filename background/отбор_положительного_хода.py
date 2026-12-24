"""Радиальная проверка квадратичного ограничения для v=√s."""

import argparse

import numpy as np
from scipy.integrate import quad, solve_bvp
from scipy.optimize import brentq

from .конечный_источник_с_переносом import compact_profile


def solve_profile(strength, radius=1., *, regularized=True, tolerance=2e-8, nodes=301):
    """Единицы: γ/2=1 и масштаб пространственной добавки ℓ=1."""
    if strength < 0 or radius <= 0:
        raise ValueError('Нужны неотрицательная плотность и положительный радиус.')
    grid = np.linspace(0., radius, nodes)

    def density(r):
        return strength*compact_profile(r, radius)[0]**2

    if regularized:
        def equation(r, y):
            return np.vstack((y[1], y[2], y[3], y[2]-density(r)*y[0]))

        def boundary(left, right):
            return (left[0], left[2], right[1]+right[2]-1, right[3]+right[2])

        initial = np.vstack((grid, np.ones_like(grid), np.zeros((2, nodes))))
    else:
        def equation(r, y):
            return np.vstack((y[1], density(r)*y[0]))

        def boundary(left, right):
            return (left[0], right[1]-1)

        initial = np.vstack((grid, np.ones_like(grid)))

    solution = solve_bvp(equation, boundary, grid, initial, tol=tolerance, max_nodes=30000)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution, density


def profile_readings(strength, radius=1., *, tolerance=2e-8, nodes=301):
    solution, density = solve_profile(strength, radius, tolerance=tolerance, nodes=nodes)
    edge = solution.y[:, -1]
    tail = radius-edge[0]+edge[2]
    source_energy = quad(lambda r: density(r)*solution.sol(r)[0]*r, 0., radius,
                         epsabs=1e-10, epsrel=1e-9)[0]

    def energy_integrand(r):
        y, derivative, second, _ = solution.sol(r)
        return density(r)*y*y+(derivative-y/r)**2+second**2

    def exterior_energy(r):
        exponential = edge[2]*np.exp(radius-r)
        return ((tail-exponential)/r-exponential)**2+exponential**2

    energy = quad(energy_integrand, 0., radius, epsabs=1e-10, epsrel=1e-9)[0]
    energy += quad(exterior_energy, radius, np.inf, epsabs=1e-10, epsrel=1e-9)[0]
    center = solution.y[1, 0]
    root = None
    if center < 0 < edge[0]:
        root = brentq(lambda r: solution.sol(r)[0]/r, 1e-8*radius, radius)
    return dict(strength=strength, center=center, edge=edge[0]/radius, root=root,
                energy=energy, tail=tail, source_energy=source_energy,
                residual=float(np.max(solution.rms_residuals)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('strength', nargs='*', type=float)
    parser.add_argument('--radius', type=float, default=1.)
    args = parser.parse_args()
    for value in args.strength:
        print(profile_readings(value, args.radius))


if __name__ == '__main__':
    main()
