"""Стационарные сферические состояния Ψ в скалярных профилях f и p.

Используются единицы c=mu=1 и 2*pi*G/c^4=1. Пространственный радиус
изотропный. Физические коэффициенты восстановлены в рабочем черновике.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_bvp


def _equations(radius, values, parameter):
    """Радиальные уравнения вариации по phi, p и f."""
    phi, phi_r, f, f_r, p, p_r = values
    omega = parameter[0]
    phi_rr = (
        -(2 / radius + p_r / p + f_r / f) * phi_r
        - (f**6 * omega**2 / p**2 - f**4) * phi
    )
    f_rr = (
        -2 * f_r / radius
        - f**7 * omega**2 * phi**2 / p**2
        - f * phi_r**2
        - f**5 * phi**2
    )
    p_rr = (
        -2 * p_r / radius
        + 7 * f**6 * omega**2 * phi**2 / p
        - p * phi_r**2
        - 5 * p * f**4 * phi**2
    )
    return np.vstack((phi_r, phi_rr, f_r, f_rr, p_r, p_rr))


def _initial_guess(radius, central_amplitude):
    decay = 0.3
    phi = central_amplitude * np.exp(-decay * radius)
    phi_r = -decay * phi
    phi_r[0] = 0
    potential = 0.5 * central_amplitude / (1 + radius)
    potential_r = -0.5 * central_amplitude / (1 + radius) ** 2
    potential_r[0] = 0
    return np.vstack(
        (phi, phi_r, 1 + potential, potential_r,
         1 - potential, -potential_r)
    )


def solve_state(
    central_amplitude,
    previous=None,
    outer_radius=50.0,
    points=900,
    tolerance=2e-5,
):
    """Решить основное состояние с заданной центральной амплитудой."""
    if central_amplitude <= 0:
        raise ValueError("Центральная амплитуда должна быть положительной")
    radius = np.linspace(1e-4, outer_radius, points)
    if previous is None:
        guess = _initial_guess(radius, central_amplitude)
        omega_guess = 0.7
    else:
        guess = previous.sol(radius)
        factor = central_amplitude / guess[0, 0]
        guess[0] *= factor
        guess[1] *= factor
        omega_guess = float(previous.p[0])

    def boundaries(left, right, parameter):
        omega = parameter[0]
        decay = np.sqrt(max(1 - omega**2, 1e-12))
        return np.array(
            [
                left[0] - central_amplitude,
                left[1],
                left[3],
                left[5],
                right[1] + (decay + 1 / outer_radius) * right[0],
                right[2] + outer_radius * right[3] - 1,
                right[4] + outer_radius * right[5] - 1,
            ]
        )

    solution = solve_bvp(
        _equations,
        boundaries,
        radius,
        guess,
        p=[omega_guess],
        tol=tolerance,
        max_nodes=30_000,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    if not 0 < solution.p[0] < 1:
        raise RuntimeError("Не получено локализованное состояние: 0<omega<1")
    probe = solution.sol(np.linspace(1e-4, outer_radius, 4000))[0]
    if np.count_nonzero(probe[:-1] * probe[1:] < 0):
        raise RuntimeError("Решатель перешёл на возбуждённую ветвь с узлами")
    return solution


def radial_constraint_residual(solution, outer_radius=50.0, points=2000):
    """Максимальная относительная невязка радиальной связи эталона ОТО."""
    radius = np.linspace(2e-3, 0.95 * outer_radius, points)
    phi, phi_r, f, f_r, p, p_r = solution.sol(radius)
    omega = float(solution.p[0])
    geometry = 2 * (
        2 * radius * f_r * p_r + f * p_r + p * f_r
    ) / (radius * f * p)
    radial_pressure = (
        phi_r**2 + f**6 * omega**2 * phi**2 / p**2 - f**4 * phi**2
    )
    residual = geometry - 4 * radial_pressure
    scale = max(
        float(np.max(np.abs(geometry))),
        float(np.max(4 * np.abs(radial_pressure))),
        1e-9,
    )
    return float(np.max(np.abs(residual)) / scale)


def describe_state(solution, central_amplitude, outer_radius=50.0):
    """Вернуть наблюдаемые характеристики найденного состояния."""
    radius = np.linspace(1e-4, outer_radius, 4000)
    phi, _, f, f_r, p, _ = solution.sol(radius)
    omega = float(solution.p[0])
    charge_density = radius**2 * f**7 * phi**2 / p
    charge = cumulative_trapezoid(charge_density, radius, initial=0)
    radius_90 = float(np.interp(0.9 * charge[-1], charge, radius))
    f_90 = float(np.interp(radius_90, radius, f))
    mass_parameter = float(-outer_radius**2 * solution.sol(outer_radius)[3])
    return {
        "central_amplitude": float(central_amplitude),
        "frequency": omega,
        "central_rate": float(p[0] / f[0]),
        "mass_parameter": mass_parameter,
        "charge_radius_90": radius_90,
        "compactness_90": float(4 * mass_parameter / (f_90**2 * radius_90)),
        "radial_constraint_residual": radial_constraint_residual(
            solution, outer_radius
        ),
    }


def solve_sequence(amplitudes=None, **solver_options):
    """Продолжить безузловую ветвь по центральной амплитуде Ψ."""
    if amplitudes is None:
        amplitudes = np.arange(0.04, 0.61, 0.04)
    previous = None
    states = []
    outer_radius = solver_options.get("outer_radius", 50.0)
    for amplitude in amplitudes:
        solution = solve_state(float(amplitude), previous, **solver_options)
        states.append(describe_state(solution, amplitude, outer_radius))
        previous = solution
    return states


if __name__ == "__main__":
    for state in solve_sequence():
        print(state)
