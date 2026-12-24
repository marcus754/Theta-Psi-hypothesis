"""Проверки сильнополевых орбит скалярной ветви."""

import sympy as sp

from сильнополевые_орбиты_скалярной_ветви import (
    massive_circular_orbits,
    photon_orbit,
    reference_differences,
)


def test_photon_orbit_is_exact():
    condition, radius, impact = photon_orbit()
    m = sp.Symbol("m", positive=True)
    assert sp.simplify(condition.subs(sp.Symbol("r", positive=True), radius)) == 0
    assert radius == 2 * m
    assert impact == 2 * sp.E * m


def test_massive_stability_boundary_is_exact():
    result = massive_circular_orbits()
    assert result["radius_over_m"] == 3 + sp.sqrt(5)
    assert 0.063 < float(result["frequency_m_over_c"]) < 0.064


def test_strong_observables_differ_from_reference():
    differences = reference_differences()
    assert 0.046 < float(differences["impact_relative"]) < 0.047
    assert -0.070 < float(differences["frequency_relative"]) < -0.069
