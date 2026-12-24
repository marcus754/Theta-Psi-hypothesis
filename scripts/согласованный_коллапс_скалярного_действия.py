"""Сжатие слоя Ψ с предварительно согласованным сферическим полем q."""

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp

from сферическая_эволюция_скалярного_действия import (
    RadialAction,
    coefficients,
)


def _matter_profiles(radius, amplitude, center, width, wave_number):
    envelope = amplitude*np.exp(-((radius-center)/width)**2/2)
    envelope_r = -(radius-center)*envelope/width**2
    amplitude_squared = envelope**2
    gradient_squared = envelope_r**2+wave_number**2*amplitude_squared
    return envelope, amplitude_squared, gradient_squared


def consistent_initial_state(
    model, amplitude=0.07, center=4.0, width=0.7, wave_number=2.0,
    tolerance=2e-5,
):
    """Построить мгновенное q с нулевым начальным ускорением поля.

    В центре q'=0, на внешней границе q'+q/r=0. Амплитуда продолжается
    от слабого слоя, чтобы оставаться на связанной положительной ветви.
    """
    if min(amplitude, center, width, wave_number, tolerance) <= 0:
        raise ValueError("Параметры начального слоя должны быть положительными")
    inner_points = max(300, 2*model.cells//3)
    outer_points = max(500, model.cells)
    grid = np.unique(np.concatenate((
        np.geomspace(1e-6, min(1.0, model.outer/2), inner_points),
        np.linspace(min(1.0, model.outer/2), model.outer, outer_points),
    )))
    previous = None
    levels = np.linspace(min(0.01, amplitude), amplitude,
                         max(2, int(np.ceil(amplitude/0.005))))

    for level in levels:
        def equations(radius, state):
            _, amp2, grad2 = _matter_profiles(
                radius, level, center, width, wave_number,
            )
            q = state[0]
            n, ct, cs, cm, dn, dct, dcs, dcm = coefficients()(q)
            frequency2 = (
                model.mu**2*cm+model.c**2*cs*wave_number**2
            )/ct
            source = (
                dct*frequency2*amp2
                -model.c**2*dcs*grad2-model.mu**2*dcm*amp2
            )/2
            return np.vstack((state[1], -2*state[1]/radius-source/model.kappa))

        def boundaries(left, right):
            return np.array([left[1], right[1]+right[0]/model.outer])

        guess = np.zeros((2, grid.size)) if previous is None else previous.sol(grid)
        solution = solve_bvp(
            equations, boundaries, grid, guess,
            tol=tolerance, max_nodes=50_000,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        previous = solution

    q = previous.sol(model.r)[0]
    if np.min(q) <= 0 or np.max(q) >= 1:
        raise RuntimeError("Согласованное поле вышло из ветви 0<q<1")
    envelope, _, _ = _matter_profiles(
        model.r, amplitude, center, width, wave_number,
    )
    p = envelope*np.cos(wave_number*model.r)
    z = -envelope*np.sin(wave_number*model.r)
    _, ct, cs, cm, *_ = coefficients()(q)
    frequency = np.sqrt(
        (model.mu**2*cm+model.c**2*cs*wave_number**2)/ct
    )
    state = np.zeros((6, model.cells))
    state[0], state[1], state[2] = q, p, z
    state[4], state[5] = ct*frequency*z, -ct*frequency*p
    outer_q, outer_q_r = previous.sol(model.outer)
    return state.ravel(), dict(
        exterior_strength=float(model.outer*outer_q),
        robin_residual=float(outer_q_r+outer_q/model.outer),
        central_q=float(previous.sol(1e-6)[0]),
        maximum_q=float(np.max(q)),
    )


def oriented_charge(model, state):
    """Плотность заряда с ориентацией полного сохраняемого заряда."""
    q, p, z, _, pp, pz = state.reshape(6, model.cells)
    density = p*pz-z*pp
    total = np.sum(model.volume*density)
    if total == 0:
        raise ValueError("Полный фазовый заряд равен нулю")
    oriented = np.sign(total)*density
    opposite = np.sum(model.volume*np.maximum(-oriented, 0))
    absolute = np.sum(model.volume*np.abs(oriented))
    return oriented, float(opposite/absolute)


def charge_quantiles(model, state, fractions=(0.5, 0.8, 0.9, 0.95)):
    """Радиусы и местные темпы для долей ориентированного фазового заряда."""
    q = state.reshape(6, model.cells)[0]
    density, _ = oriented_charge(model, state)
    accumulated = np.cumsum(model.volume*density)
    total = accumulated[-1]
    rows = {}
    for fraction in fractions:
        target = fraction*total
        crossings = np.flatnonzero(accumulated >= target)
        if not crossings.size:
            raise RuntimeError("Не найден радиус заданной доли заряда")
        index = int(crossings[0])
        if index == 0:
            radius = float(model.r[0])
        else:
            radius = float(np.interp(
                target, accumulated[index-1:index+1],
                model.r[index-1:index+1],
            ))
        local_q = float(np.interp(radius, model.r, q))
        rows[str(fraction)] = dict(
            radius=radius, q=local_q, rate=(1-local_q)/(1+local_q),
        )
    return rows


def evolve_consistent(
    cells=384, outer=96.0, end=100.0, amplitude=0.07,
    q_limit=0.9999, samples=101, rtol=8e-7,
):
    """Эволюция согласованного слоя и наблюдаемые по удалённым часам."""
    if end <= 0 or samples < 3 or not 0.9 < q_limit < 1:
        raise ValueError("Неверны время, число отсчётов или предел q")
    model = RadialAction(cells=cells, outer=outer)
    initial, initialization = consistent_initial_state(model, amplitude=amplitude)

    def threshold(_, state):
        return q_limit-np.max(state.reshape(6, cells)[0])
    threshold.terminal = True
    threshold.direction = -1
    solution = solve_ivp(
        model.rhs, (0, end), initial, method="DOP853",
        rtol=rtol, atol=rtol/100, max_step=model.dr/3,
        dense_output=True, events=threshold,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    times = np.linspace(0, solution.t[-1], samples)
    states = solution.sol(times).T
    observations = []
    for time, state in zip(times, states):
        row = model.observe(state)
        _, opposite_fraction = oriented_charge(model, state)
        row.update(
            time=float(time), quantiles=charge_quantiles(model, state),
            opposite_charge_fraction=opposite_fraction,
        )
        observations.append(row)
    initial_observation = observations[0]
    slow = [row for row in observations if row["s_min"] < 0.05]
    decay_time = None
    if len(slow) >= 3:
        slope, intercept = np.polyfit(
            [row["time"] for row in slow],
            np.log([row["s_min"] for row in slow]), 1,
        )
        decay_time = float(-1/slope)
    return dict(
        initialization=initialization,
        end=float(times[-1]), threshold_reached=bool(solution.t_events[0].size),
        initial=initial_observation, final=observations[-1],
        minimum_rate=min(row["s_min"] for row in observations),
        fitted_decay_time=decay_time,
        energy_error=max(
            abs(row["energy"]/initial_observation["energy"]-1)
            for row in observations
        ),
        charge_error=max(
            abs(row["charge"]/initial_observation["charge"]-1)
            for row in observations
        ),
        history=observations,
    )


if __name__ == "__main__":
    result = evolve_consistent()
    print({key: value for key, value in result.items() if key != "history"})
