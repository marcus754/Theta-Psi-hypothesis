"""Перенос стационарного состояния Ψ в связанный динамический решатель."""

from __future__ import annotations

import numpy as np

from совместный_сферический_коллапс import ConstrainedCollapse
from стационарное_двухскалярное_пси import solve_state


def solve_stationary_branch(
    central_amplitude=0.08, outer_isotropic=40.0, points=600,
):
    if central_amplitude <= 0:
        raise ValueError("Центральная амплитуда должна быть положительной")
    steps = max(1, int(np.ceil(central_amplitude/0.04)))
    amplitudes = np.linspace(central_amplitude/steps, central_amplitude, steps)
    solution = None
    for amplitude in amplitudes:
        solution = solve_state(
            float(amplitude),
            previous=solution,
            outer_radius=outer_isotropic,
            points=points,
            tolerance=5e-5,
        )
    return solution


def stationary_dynamic_state(
    central_amplitude=0.08,
    cells=320,
    outer=30.0,
    outer_isotropic=40.0,
):
    """Построить один временной срез стационарной звезды."""
    solution = solve_stationary_branch(
        central_amplitude=central_amplitude,
        outer_isotropic=outer_isotropic,
    )
    isotropic = np.linspace(1e-4, outer_isotropic, 5000)
    phi, _, f, f_r, p, _ = solution.sol(isotropic)
    areal = isotropic*f**2
    areal_derivative = f**2+2*isotropic*f*f_r
    radial_scale = f**2/areal_derivative
    rate = p/f
    if np.any(np.diff(areal) <= 0) or areal[-1] <= outer:
        raise RuntimeError("Не получено однозначное преобразование радиуса")

    model = ConstrainedCollapse(
        cells=cells,
        outer=outer,
        field_mass=1.0,
        gravitation=1/(2*np.pi),
    )
    radius = model.radius
    field_1 = np.interp(radius, areal, phi)
    field_2 = np.zeros(cells)
    reference_scale = np.interp(radius, areal, radial_scale)
    reference_rate = np.interp(radius, areal, rate)
    omega = float(solution.p[0])
    momentum_1 = np.zeros(cells)
    momentum_2 = -reference_scale/reference_rate*omega*field_1
    for values in (field_1, field_2, momentum_1, momentum_2):
        values[-1] = 0.0
    state = np.vstack(
        (field_1, momentum_1, field_2, momentum_2),
    ).ravel()
    solved_scale, solved_rate, _ = model.constraints(state)
    # Первые узлы используют отдельную регулярную формулу центра и не входят
    # в проверку главной внутренней схемы.
    interior = slice(4, -4)
    scale_error = np.max(np.abs(
        solved_scale[interior]/reference_scale[interior]-1,
    ))
    rate_error = np.max(np.abs(
        solved_rate[interior]/reference_rate[interior]-1,
    ))
    return model, state, {
        "omega": omega,
        "scale_error": float(scale_error),
        "rate_error": float(rate_error),
        "reference_scale": reference_scale,
        "reference_rate": reference_rate,
    }


def stationarity_residual(model, state, omega):
    """Сравнить уравнение движения с чистым вращением фазы."""
    field_1, _, _, _ = model.unpack(state)
    radial_scale, rate, _ = model.constraints(state)
    actual = model.unpack(model.rhs(0.0, state))
    expected = np.zeros_like(actual)
    expected[1] = -radial_scale/rate*omega**2*field_1
    expected[2] = -omega*field_1
    interior = slice(4, -4)
    scale = max(float(np.max(np.abs(expected[:, interior]))), 1e-12)
    return float(np.max(np.abs(
        actual[:, interior]-expected[:, interior],
    ))/scale)


if __name__ == "__main__":
    model, state, data = stationary_dynamic_state()
    print({
        key: value for key, value in data.items()
        if not isinstance(value, np.ndarray)
    })
    print("Невязка стационарности:",
          stationarity_residual(model, state, data["omega"]))
    print("Наблюдаемые:", model.observe(state))
