"""Сильная скалярная редукция Θ=s^2I для конечного источника Ψ."""

import numpy as np
from scipy.integrate import cumulative_trapezoid, simpson, solve_bvp

from конечный_источник_из_комплексного_пси import solve_weak_ground_state


def _initial_profile(grid):
    weak = solve_weak_ground_state(include_profile=True)
    amplitude = np.interp(grid, weak["radius_grid"], weak["amplitude"])
    potential = np.interp(grid, weak["radius_grid"], weak["potential"])
    return np.vstack(
        (amplitude, np.gradient(amplitude, grid),
         potential, np.gradient(potential, grid))
    )


def _solve_one(amplitude, grid, guess, frequency, tolerance):
    scale_squared = np.sqrt(2.0) * amplitude
    scale = np.sqrt(scale_squared)
    u_factor = amplitude / np.sqrt(2.0)

    def equations(x, values, parameter):
        f, f_x, v, v_x = values
        omega = parameter[0]
        u = u_factor * v
        s = np.exp(-u)
        f_xx = (
            -2 * f_x / x
            + 3 * u_factor * v_x * f_x
            - (omega**2 / s**4 - 1 / s**2) * f / scale_squared
        )
        v_xx = (
            -2 * v_x / x
            - omega**2 * f**2 / (2 * s)
            - 1.5 * s**3 * scale_squared * f_x**2
            - 0.5 * s * f**2
        )
        return np.vstack((f_x, f_xx, v_x, v_xx))

    def boundaries(left, right, parameter):
        omega = parameter[0]
        decay = np.sqrt(max(1 - omega**2, 1e-12)) / scale
        outer_radius = grid[-1]
        return np.array(
            [left[0] - 1, left[1], left[3],
             right[1] + (decay + 1 / outer_radius) * right[0],
             right[3] + right[2] / outer_radius]
        )

    return solve_bvp(
        equations, boundaries, grid, guess, p=[frequency],
        tol=tolerance, max_nodes=30_000
    )


def solve_sequence(
    amplitudes=None, radius=35.0, points=900, tolerance=2e-5,
    include_profiles=False,
):
    """Продолжить основное состояние по центральной амплитуде."""
    if amplitudes is None:
        amplitudes = np.arange(0.1, 1.101, 0.025)
    amplitudes = np.asarray(amplitudes, dtype=float)
    if np.any(amplitudes <= 0) or np.any(np.diff(amplitudes) <= 0):
        raise ValueError("Амплитуды должны быть положительными и возрастать")
    grid = np.linspace(1e-4, radius, points)
    guess = _initial_profile(grid)
    weak = solve_weak_ground_state()
    frequency = 1 - weak["eigenvalue"] * amplitudes[0] / np.sqrt(2)
    sequence = []

    for central_amplitude in amplitudes:
        solution = _solve_one(
            central_amplitude, grid, guess, frequency, tolerance
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        f, _, v, v_x = solution.sol(grid)
        frequency = float(solution.p[0])
        scale = np.sqrt(np.sqrt(2.0) * central_amplitude)
        u_factor = central_amplitude / np.sqrt(2.0)
        s = np.exp(-u_factor * v)
        common = np.sqrt(central_amplitude) / 2**0.75
        density = grid**2 * f**2 / s
        accumulated = cumulative_trapezoid(density, grid, initial=0)
        radius_90_y = np.interp(0.9 * accumulated[-1], accumulated, grid)
        mass = common * (-grid[-1] ** 2 * v_x[-1])
        charge = frequency * common * simpson(density, x=grid)
        radius_90 = radius_90_y / scale
        light_orbit_condition = 1 + 2 * grid * u_factor * v_x
        state = {
                "central_amplitude": float(central_amplitude),
                "frequency": frequency,
                "central_u": float(u_factor * v[0]),
                "central_s": float(s[0]),
                "mass": float(mass),
                "charge": float(charge),
                "radius_90": float(radius_90),
                "compactness_90": float(mass / radius_90),
                "min_light_orbit_condition": float(
                    np.min(light_orbit_condition)
                ),
                "nodes": int(np.count_nonzero(f[:-1] * f[1:] < 0)),
        }
        if include_profiles:
            state["radius_grid"] = grid / scale
            state["u_profile"] = u_factor * v
            state["u_derivative"] = u_factor * v_x * scale
        sequence.append(state)
        guess = solution.sol(grid)
    return sequence


def first_turning_point(sequence):
    """Найти первый максимум массы в рассчитанной последовательности."""
    masses = np.array([state["mass"] for state in sequence])
    index = int(np.argmax(masses))
    if index == 0 or index == len(sequence) - 1:
        raise ValueError("Максимум не заключён внутри последовательности")
    return sequence[index]


if __name__ == "__main__":
    states = solve_sequence()
    print("Число состояний:", len(states))
    print("Первый поворот:", first_turning_point(states))
