"""Независимые проверки линеаризации, связей и физической растущей моды."""

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from .конечный_источник_тетта import solve
from .проверка_связанных_часов import closest, diagnostics
from .сравнение_источников_равной_массы import XI, EPSILON, equal_mass_solutions
from .спектр_связанных_источников import assemble
from .совместные_радиальные_возмущения import hessians
from .свободный_фазовый_отклик import cycle_measurements


@pytest.fixture(scope='module')
def pair():
    return equal_mass_solutions(outer=140., inner=.00025, tolerance=2e-8)


def test_kinetic_rows_and_scalar_normalization(pair):
    sol, _ = pair[0]
    r = np.array([0.2, 1., 3., 20.])
    nu, _, radial, z, _ = sol.sol(r)
    h = hessians(sol, r)
    assert np.all(h[:, [10, 12], :] == 0)  # N и β сохраняют строки связей.
    for j in (13, 14):
        np.testing.assert_allclose(h[:, j, j], r**2*np.exp(radial-nu))
    np.testing.assert_allclose(h[:, 11, 13], -2*XI*z*r**2*np.exp(radial-nu))


def test_linearized_operator_on_tangent_to_exact_stationary_family(pair):
    # ∂zc от нелинейного решения даёт δq=x+t y, y_v=−z ∂zcω.
    # Поэтому независимо от найденных частот S x + J y = 0 внутри области.
    sol, zc = pair[0]
    h = 0.0001
    adjacent = [solve(zc+sign*h, XI, EPSILON, 140., 2e-8, sol, .00025)
                for sign in (1, -1)]
    assert all(item.success for item in adjacent)
    degree = 4
    stiffness, skew, _, free, mesh = assemble(sol, 80., 55, degree)
    count = len(mesh)
    edges = mesh[::degree]
    rlocal = (edges[:-1,None] + (1+leggauss(degree)[0])*np.diff(edges)[:,None]/2).ravel()
    states, frequencies = [], []
    for near in adjacent:
        nu, _, _, z, _ = near.sol(mesh)
        offset = sol.sol(80.)[0] - nu[-1]
        states.append(np.r_[nu+offset, np.zeros(count), z, np.zeros(count),
                            near.sol(rlocal)[2]])
        frequencies.append(near.p[0]*np.exp(offset))
    tangent = ((states[0]-states[1])/(2*h))[free]
    drift = np.zeros(5*count-1)
    drift[3*count:4*count] = -sol.sol(mesh)[3]*(frequencies[0]-frequencies[1])/(2*h)
    drift = drift[free]
    defect = stiffness @ tangent + skew @ drift
    scale = abs(stiffness) @ abs(tangent) + abs(skew) @ abs(drift)
    assert np.max(abs(defect)) < 2e-6*np.max(scale)


def test_growth_survives_boundary_shift_and_satisfies_charge_balance(pair):
    sol, _ = pair[1]
    for boundary, elements in [(40., 30), (100., 60)]:
        system = assemble(sol, boundary, elements)
        s, q = closest(system, .065)
        decay, partner = closest(system, -.065)
        data = diagnostics(sol, system, s, q)
        assert abs(s - .0612173) < 2e-7 and abs(s + decay) < 1e-8
        assert data['residual'] < 2e-10
        assert data['charge_error'] < 1e-7
        assert data['outer_fraction'] < 2e-8
        assert diagnostics(sol, system, decay, partner)['overlap'] > .27


def test_oscillatory_mode_in_first_source(pair):
    sol, _ = pair[0]
    system = assemble(sol, 80., 50)
    s, q = closest(system, .031j)
    assert abs(s - .0292036j) < 2e-7
    assert diagnostics(sol, system, s, q)['charge_error'] < 1e-7


def test_free_phase_readout_after_neutral_preparation(pair):
    sol, zc = pair[0]
    system = assemble(sol, 105., 80)
    rows = cycle_measurements(sol, system, zc, width=1., dt=.04)
    np.testing.assert_array_equal(rows[:, 0], [3, 6])
    np.testing.assert_allclose(rows[:, 1], [2.787, 5.501], atol=.015)
    assert np.all(rows[:, 2:4] > 0)
