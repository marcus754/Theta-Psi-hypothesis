"""Часы и свет между общими ориентирами у источников равной энергии."""

import argparse

import numpy as np
from scipy.integrate import quad

from .конечный_источник_тетта import summary
from .сравнение_источников_равной_массы import equal_mass_solutions


def readings(solution, normalization, start, end):
    """Ход точки, радиальный отклик, время пролёта и возврата."""
    nu, _, radial_log, _, _ = solution.sol(start)
    rate = np.exp(nu - normalization)
    radial_response = np.exp(radial_log)
    end_rate = np.exp(solution.sol(end)[0] - normalization)

    def light_integrand(radius):
        nu, _, radial_log, _, _ = solution.sol(radius)
        return np.exp(radial_log - nu + normalization)

    flight = quad(light_integrand, start, end, epsabs=1e-10, epsrel=1e-10)[0]
    return np.array([rate, radial_response, end_rate / rate, flight, 2 * rate * flight])


def compare(xi, epsilon, *, outer=100., inner=0.0005, tolerance=2e-7):
    pair = equal_mass_solutions(outer, inner, tolerance, xi=xi, epsilon=epsilon,
                                bracket=(0.58, 0.86))
    data = [summary(solution, xi, epsilon) for solution, _ in pair]
    energy_error = abs(data[1]['energy'] / data[0]['energy'] - 1)
    ratios = []
    for start, end in ((1., 2.), (20., 40.)):
        first, second = [readings(solution, item['nuinf'], start, end)
                         for (solution, _), item in zip(pair, data)]
        ratios.append(second / first)
    return pair[1][1], data[0]['energy'], energy_error, *ratios


def main():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument('xi', type=float)
    command.add_argument('epsilon', type=float)
    command.add_argument('--outer', type=float, default=100.)
    command.add_argument('--inner', type=float, default=0.0005)
    command.add_argument('--tolerance', type=float, default=2e-7)
    arguments = command.parse_args()
    amplitude, energy, error, near, far = compare(
        arguments.xi, arguments.epsilon, outer=arguments.outer,
        inner=arguments.inner, tolerance=arguments.tolerance,
    )
    print(f'Амплитуда второго источника: {amplitude:.9f}')
    print(f'Полная энергия: {energy:.9f}, относительная невязка: {error:.2g}')
    print('Отношения: местный ход, радиальный отклик, отношение ходов концов, '
          'пролёт по дальним часам и возврат по местным часам')
    for start, end, ratios in ((1, 2, near), (20, 40, far)):
        print(f'{start}–{end}:', ' '.join(f'{ratio:.10f}' for ratio in ratios))


if __name__ == '__main__':
    main()
