"""Исходящие характеристики на решении скалярного действия с полной массой."""

import argparse

import numpy as np
from scipy.integrate import solve_ivp

from .конечный_источник_с_переносом import shell_profile
from .сферическая_эволюция_полной_массы import RadialHamiltonian


def arrival_event(index, target, *, terminal=False):
    def event(_, values):
        return values[index]-target

    event.terminal = terminal
    event.direction = 1
    return event


def propagate(amplitude, cells=512, end=75., outer_radius=100.):
    """Одна подготовка Ψ, одна эволюция и четыре начальные точки луча."""
    model = RadialHamiltonian(cells=cells, outer_radius=outer_radius)
    if amplitude <= 0 or not 0 < end < model.outer_radius-3.5:
        raise ValueError('Нужны положительная амплитуда и время до подхода вещества к внешней границе.')
    radius = model.radius
    profile, gradient, _ = shell_profile(radius, radius=3.5, left=1.5)
    phase = np.exp(-.6j*radius)
    psi = amplitude*profile*phase
    momentum = amplitude*(gradient+profile/radius-.6j*profile)*phase
    initial = np.array([[psi.real, psi.imag], [momentum.real, momentum.imag]]).ravel()
    ray_starts = (0., .5, 1., 2.)
    field_size = initial.size
    target = 6.
    events = [arrival_event(field_size+i, target, terminal=i == 0)
              for i in range(len(ray_starts))]

    def rhs(time, values):
        field = values[:field_size]
        root_rate, _ = model.constraint(*model.unpack(field))
        ray_rates = np.interp(values[field_size:], radius, root_rate**2)
        return np.concatenate((model.rhs(time, field), ray_rates))

    solution = solve_ivp(rhs, (0., end), np.concatenate((initial, ray_starts)), method='DOP853',
                         rtol=3e-8, atol=3e-11, max_step=model.step/3, events=events,
                         dense_output=True)
    if not solution.success:
        raise RuntimeError(solution.message)

    energy, _ = model.energy_and_mass(initial)
    min_rate, energy_error, mass_error = 1., 0., 0.
    for time in np.linspace(0., solution.t[-1], 201):
        field = solution.sol(time)[:field_size]
        root_rate, _ = model.constraint(*model.unpack(field))
        current_energy, far_energy = model.energy_and_mass(field)
        min_rate = min(min_rate, float(np.min(root_rate**2)))
        energy_error = max(energy_error, abs(current_energy/energy-1))
        mass_error = max(mass_error, abs(far_energy/current_energy-1))
    arrivals = [float(times[0]) if len(times) else None for times in solution.t_events]
    return dict(amplitude=amplitude, cells=cells, target=target, energy=energy,
                energy_radius=energy/(8*np.pi), min_rate=min_rate,
                energy_error=energy_error, mass_error=mass_error,
                launches=ray_starts, arrivals=arrivals,
                final_ray_positions=solution.y[field_size:, -1].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('amplitude', type=float)
    parser.add_argument('--cells', type=int, default=512)
    parser.add_argument('--end', type=float, default=75.)
    parser.add_argument('--outer', type=float, default=100.)
    args = parser.parse_args()
    print(propagate(args.amplitude, args.cells, args.end, args.outer))


if __name__ == '__main__':
    main()
