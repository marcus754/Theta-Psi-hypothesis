"""Независимые проверки периода, вакуумного продолжения и локальности опыта."""

import numpy as np
import pytest
from scipy.integrate import quad

from .конечный_источник_тетта import solve, summary
from .локальные_часы_в_вакууме import compare, exterior_grid, packet_spectrum, peak_clock
from .сравнение_источников_равной_массы import XI, EPSILON


@pytest.fixture(scope='module')
def source():
    solution = solve(.4, XI, EPSILON, 140., 2e-8, inner=.00025)
    assert solution.success
    return solution


def test_vacuum_branch_and_schwarzschild_reference(source):
    mass = summary(source, XI, EPSILON)['aL']
    r, distance, lapse, potential = exterior_grid(source, 8000., 10., 6600., schwarzschild=True)
    assert r[0] > 140 and distance[len(r)//2] == 0
    np.testing.assert_allclose(lapse**2, 1-2*mass/r, rtol=1e-12)
    np.testing.assert_allclose(potential, lapse**2*2*mass/r**3, rtol=1e-9)


def test_real_peaks_against_cartesian_flat_fourier_integral():
    width = 300.
    grid = exterior_grid(None, 8000., 14., 6600.)
    w, c = packet_spectrum(grid, 14., width, 16, 6.5)
    when = peak_clock((w, c), 1000)
    def derivative(y):
        frequency = np.sqrt(1+(y/width)**2)
        return y*y*np.exp(-y*y/2)*frequency*np.sin(frequency*when)
    residual = np.sqrt(2/np.pi)*quad(derivative, 0, 14, epsabs=2e-12)[0]
    assert abs(residual) < 1e-7
    assert np.sum(c*w*w*np.cos(w*when)) > .99


def test_measured_lag_with_independent_localized_packets(source):
    near, far = [packet_spectrum(exterior_grid(source, r, 14., 6600.), 14., 300., 16, 6.5)
                 for r in (8000., 16000.)]
    count, when, amplitude = compare(near, far)
    assert 0 < when < 6600.
    assert abs(count - 999.9617015) < 1e-6
    assert .99 < amplitude < 1.
