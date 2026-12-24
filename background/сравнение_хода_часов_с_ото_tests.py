"""Проверка интегрирования ОТО и сопоставления двух источников."""

import numpy as np

from .сравнение_хода_часов_с_ото import comparison, einstein_rate


def test_uniform_sphere_matches_exact_center_to_surface_rate():
    mass, surface = 0.6, 3.
    radius = np.linspace(0., surface, 501)
    boundary = np.sqrt(1 - 2 * mass / surface)
    interior = np.sqrt(1 - 2 * mass * radius**2 / surface**3)
    density = np.ones_like(radius)
    pressure = density * (interior - boundary) / (3 * boundary - interior)
    rate, scale = einstein_rate(radius, density, pressure, mass, len(radius) - 1)
    assert abs(scale - 3 * mass / surface**3) < 1e-12
    assert abs(rate - (3 * boundary - 1) / (2 * boundary)) < 1e-11


def test_two_mass_matched_gr_solutions_and_matter_profiles():
    first, second = comparison(outer=100., inner=0.0005, tolerance=2e-7, intervals=2000)
    for row in (first, second):
        assert abs(row['gr_mass'] - row['target']) < 2e-10
        assert abs(row['gr_scale'] - 0.25) < 2e-8
        assert row['gr_check'] < 3e-8
    assert first['gr_radius'] > second['gr_radius']
    assert abs(second['profile'] / first['profile'] - 0.7635211) < 1e-6
    assert abs(second['gr'] / first['gr'] - 0.7406653) < 1e-6
