"""Проверки стационарного двухскалярного решателя."""

import numpy as np

from scripts.стационарное_двухскалярное_пси import (
    describe_state,
    radial_constraint_residual,
)


def _state_and_solution():
    amplitudes = [0.04, 0.08, 0.12]
    previous = None
    from scripts.стационарное_двухскалярное_пси import solve_state
    for amplitude in amplitudes:
        previous = solve_state(
            amplitude,
            previous,
            outer_radius=40.0,
            points=600,
            tolerance=5e-5,
        )
    return previous


def test_localized_regular_state_and_radial_constraint():
    solution = _state_and_solution()
    state = describe_state(solution, 0.12, outer_radius=40.0)
    center = solution.sol(1e-4)
    assert 0 < state["frequency"] < 1
    assert 0 < state["central_rate"] < 1
    assert state["mass_parameter"] > 0
    assert abs(center[1]) < 1e-8
    assert abs(center[3]) < 1e-8
    assert abs(center[5]) < 1e-8
    assert radial_constraint_residual(solution, 40.0) < 2e-3


def test_asymptotic_mass_charges_agree():
    solution = _state_and_solution()
    outer = solution.sol(40.0)
    charge_f = -40.0**2 * outer[3]
    charge_p = -40.0**2 * outer[5]
    assert np.isclose(charge_f, -charge_p, rtol=2e-3)
