"""Проверки лучей в полном профиле скалярного источника."""

import pytest

from лучи_через_протяженный_источник import (
    deflection_angle,
    maximum_deflection,
    turning_profile,
)


@pytest.fixture(scope="module")
def state():
    return turning_profile()


def test_profile_has_no_light_orbit(state):
    assert state["min_light_orbit_condition"] > 0.56


def test_all_sampled_rays_return(state):
    for impact in (0.2, 1, 3, 5, 10, 20):
        ray = deflection_angle(state, impact)
        assert ray["turning_radius_over_mass"] > 0


def test_deflection_is_finite_and_has_maximum(state):
    maximum = maximum_deflection(state)
    assert 4.6 < maximum["impact_over_mass"] < 4.9
    assert 88 < maximum["deflection_degrees"] < 91
    assert deflection_angle(state, 1)["deflection"] < maximum["deflection"]
    assert deflection_angle(state, 10)["deflection"] < maximum["deflection"]
