"""Проверки сильной скалярной ветви конечного источника."""

from сильный_скалярный_источник import first_turning_point, solve_sequence


def test_weak_end_approaches_previous_branch():
    state = solve_sequence([0.01])[0]
    assert state["nodes"] == 0
    assert 0.99 < state["frequency"] < 1
    assert 0.012 < state["central_u"] < 0.014


def test_first_mass_turn_is_internal():
    sequence = solve_sequence([0.5, 0.6, 0.65, 0.675, 0.7, 0.725, 0.75, 0.8])
    turn = first_turning_point(sequence)
    assert 0.675 <= turn["central_amplitude"] <= 0.725
    assert turn["mass"] > sequence[0]["mass"]
    assert turn["mass"] > sequence[-1]["mass"]
    assert 0.59 < turn["central_s"] < 0.62


def test_turning_state_is_finite_and_horizonless():
    sequence = solve_sequence([0.5, 0.6, 0.7, 0.8])
    turn = first_turning_point(sequence)
    assert turn["central_s"] > 0
    assert turn["radius_90"] > 0
    assert 0.22 < turn["compactness_90"] < 0.25
    assert turn["min_light_orbit_condition"] > 0.5
