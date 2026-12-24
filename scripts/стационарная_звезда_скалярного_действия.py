"""Стационарные сферические состояния текущего скалярного действия Θ–Ψ."""

import numpy as np
import warnings
from scipy.integrate import cumulative_trapezoid, simpson, solve_bvp


def _coefficients(u):
    """Коэффициенты через u=-ln(s), устойчивые при малом темпе."""
    s = np.exp(-u)
    q = (1-s)/(1+s)
    h = 2*s/(1+s)**2  # dq/du
    ct = 64/(s*(1+s)**6)
    cs = 4*s/(1+s)**2
    cm = 64*s/(1+s)**6
    ct_u = ct*(1+6*s/(1+s))
    cs_u = -q*cs
    cm_u = cm*(-1+6*s/(1+s))
    return s, q, h, ct, cs, cm, ct_u, cs_u, cm_u


def _solve_one(central_q, grid, guess, frequency, tolerance):
    central_u = 2*np.arctanh(central_q)
    if guess is None:
        amplitude = 0.04*np.exp(-0.2*grid)
        values = np.vstack((
            amplitude, -0.2*amplitude,
            central_u/(1+grid), -central_u/(1+grid)**2,
        ))
    else:
        values = guess.sol(grid)

    def equations(radius, state, parameter):
        amplitude, amplitude_r, u, u_r = state
        omega = parameter[0]
        _, q, h, ct, cs, cm, ct_u, cs_u, cm_u = _coefficients(u)
        amplitude_rr = (
            -2*amplitude_r/radius
            -cs_u*u_r*amplitude_r/cs
            -(ct*omega**2-cm)*amplitude/cs
        )
        matter_u = (
            ct_u*omega**2*amplitude**2
            -cs_u*amplitude_r**2-cm_u*amplitude**2
        )/2
        u_rr = -2*u_r/radius+q*u_r**2-matter_u/h**2
        return np.vstack((amplitude_r, amplitude_rr, u_r, u_rr))

    def boundaries(left, right, parameter):
        omega = parameter[0]
        decay = np.sqrt(max(1-omega**2, 1e-12))
        outer = grid[-1]
        return np.array([
            left[1], left[2]-central_u, left[3],
            right[1]+(decay+1/outer)*right[0],
            right[3]+right[2]/outer,
        ])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return solve_bvp(
            equations, boundaries, grid, values, p=[frequency],
            tol=tolerance, max_nodes=30_000,
        )


def solve_sequence(
    central_q_values=None, outer=60.0, points=1200, tolerance=2e-5,
    include_profiles=False,
):
    """Продолжить безузловую стационарную ветвь по центральному q."""
    if central_q_values is None:
        central_q_values = np.arange(0.05, 0.851, 0.05)
    central_q_values = np.asarray(central_q_values, dtype=float)
    if (np.any(central_q_values <= 0) or np.any(central_q_values >= 1)
            or np.any(np.diff(central_q_values) <= 0)):
        raise ValueError("Нужна возрастающая последовательность 0<q(0)<1")
    if outer <= 1 or points < 100:
        raise ValueError("Нужны outer>1 и points>=100")

    inner_points = points//2
    grid = np.unique(np.concatenate((
        np.geomspace(1e-6, 1.0, inner_points),
        np.linspace(1.0, outer, points-inner_points+1),
    )))
    guess = None
    frequency = 0.97
    states = []
    for central_q in central_q_values:
        solution = _solve_one(
            central_q, grid, guess, frequency, tolerance,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        amplitude, amplitude_r, u, u_r = solution.sol(grid)
        frequency = float(solution.p[0])
        s, q, h, ct, cs, cm, *_ = _coefficients(u)
        q_r = h*u_r
        charge_density = grid**2*ct*frequency*amplitude**2
        accumulated = cumulative_trapezoid(charge_density, grid, initial=0)
        radius_90 = np.interp(0.9*accumulated[-1], accumulated, grid)
        energy_density = grid**2*(
            q_r**2+ct*frequency**2*amplitude**2
            +cs*amplitude_r**2+cm*amplitude**2
        )/2
        exterior_strength = float(-grid[-1]**2*q_r[-1])
        energy_in_domain = float(
            4*np.pi*simpson(energy_density, x=grid)
        )
        # Для q=a/r за внешней границей остаётся энергия 2πa²/R.
        exterior_energy = 2*np.pi*exterior_strength**2/grid[-1]
        resolved = np.abs(amplitude) > 1e-9*np.max(np.abs(amplitude))
        resolved_pairs = resolved[:-1] & resolved[1:]
        node_count = np.count_nonzero(
            (amplitude[:-1]*amplitude[1:] < 0) & resolved_pairs
        )
        state = dict(
            central_q=float(central_q), central_s=float(s[0]),
            central_amplitude=float(amplitude[0]), frequency=frequency,
            exterior_strength=exterior_strength,
            charge=float(4*np.pi*simpson(charge_density, x=grid)),
            energy=energy_in_domain+exterior_energy,
            energy_in_domain=energy_in_domain,
            exterior_energy=float(exterior_energy),
            charge_radius_90=float(radius_90),
            nodes=int(node_count),
        )
        if include_profiles:
            state.update(
                radius=grid, amplitude=amplitude,
                amplitude_r=amplitude_r, q=q, q_r=q_r, s=s,
                u=u, u_r=u_r,
            )
        states.append(state)
        guess = solution
    return states


if __name__ == "__main__":
    for row in solve_sequence():
        print(row)
