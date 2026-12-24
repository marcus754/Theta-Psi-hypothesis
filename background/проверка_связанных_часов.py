"""Проверка устойчивости двух источников до сравнения местных фазовых часов."""

import numpy as np

from .конечный_источник_тетта import vacuum_charge
from .сравнение_источников_равной_массы import EPSILON, describe, equal_mass_solutions
from .спектр_связанных_источников import assemble, constraint_error, modes, sampled_mode


def closest(system, shift):
    values, vectors = modes(system, shift, number=4)
    index = np.argmin(abs(values - shift))
    return values[index], vectors[:, index]


def diagnostics(solution, system, exponent, vector, degree=4):
    r, weight, (dn, dl, _, u, v) = sampled_mode(system, vector, degree)
    nu, _, radial, z, _ = solution.sol(r)
    zc = solution.y[3, 0]
    w = solution.p[0]
    # Линейная вариация полного фазового заряда на срезе.
    measure = weight * r**2 * np.exp(radial - nu)
    changes = np.array([w*z**2*(dl-dn), 2*w*z*u, -exponent*z*v])
    charge_error = abs(np.sum(changes * measure)) / np.sum(abs(changes) * measure)
    # Отклик на импульс в уравнении амплитуды. Для вычета растущего
    # решения эту величину нужно взять у левой моды, т.е. при −s.
    window = weight * r**2 * np.exp(nu + radial - r**2 / 2)
    overlap = abs(np.sum(window * u) / np.sum(window))
    amplitude_norm = weight*r**2*np.exp(radial)*abs(u)**2
    outer_fraction = np.sum(amplitude_norm[r>20]) / np.sum(amplitude_norm)
    return dict(charge_error=charge_error, overlap=overlap, outer_fraction=outer_fraction,
                field_change=np.max(abs(dl[r<5]))*zc,
                residual=max(constraint_error(system, exponent, vector)))


def evaluate(solution, zc, boundary, elements, compact, degree=4):
    system = assemble(solution, boundary, elements, degree)
    shift = 0.065 if compact else 0.031j
    s, vector = closest(system, shift)
    other, partner = closest(system, -shift)
    data = diagnostics(solution, system, s, vector, degree)
    dual = diagnostics(solution, system, other, partner, degree)
    nuinf = vacuum_charge(solution.x[-1], *solution.y[:2, -1], EPSILON)[1]
    data.update(exponent=s * np.exp(-nuinf), pair_error=abs(s + other),
                left_overlap=dual['overlap'])
    if compact:
        _, skew, mass = system[:3]
        # Для вещественного s левый собственный вектор получается из −s.
        # При простом корне это знаменатель вычета; он проверяется явно.
        derivative = (skew - 2*s*mass) @ vector
        data['pole_factor'] = abs(np.vdot(partner, derivative)) / (
            np.linalg.norm(partner) * np.linalg.norm(derivative))
        data['growth_source_cycles'] = solution.p[0] / (2*np.pi*s.real)
        ref = describe(solution, zc)['reference']
        data['growth_trial_cycles'] = ref / (2*np.pi*data['exponent'].real)
    return data


def main():
    pair = equal_mass_solutions(outer=140., inner=.00025, tolerance=2e-8)
    for i, (solution, zc) in enumerate(pair):
        for boundary, elements, degree in [(40, 30, 4), (80, 50, 4), (120, 80, 4),
                                           (120, 100, 5)]:
            result = evaluate(solution, zc, boundary, elements, i == 1, degree)
            print(f'Источник {i+1}, граница {boundary}, элементов {elements}, степень {degree}')
            print(' '.join(f'{key}={value:.9g}' for key, value in result.items()), flush=True)


if __name__ == '__main__':
    main()
