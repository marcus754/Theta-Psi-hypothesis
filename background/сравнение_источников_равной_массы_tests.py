"""Проверки сопоставления при равной энергии и неоднозначности отражения."""

import numpy as np
import pytest
import sympy as sp

from .сравнение_источников_равной_массы import equal_mass_pair


@pytest.fixture(scope='module')
def pair():
    return equal_mass_pair()


def test_equal_energy_distinct_sources(pair):
    first, second = pair
    assert abs(second['energy'] - first['energy']) < 2e-9
    assert first['zc'] < second['zc']
    assert first['half_radius'] > second['half_radius']
    assert abs(first['charge'] - second['charge']) > 0.04
    for state in pair:
        assert state['constraint'] < 2e-9


def test_central_trial_frequency_and_reference_normalization(pair):
    first, second = pair
    for state in pair:
        assert state['clock_check'] < 1e-10
        assert abs(state['reference'] - 0.96887943) < 1e-6
        assert np.isclose(state['rate'], np.sqrt(state['theta_00'] * state['mu_squared'])
                          / state['reference'], rtol=1e-12, atol=0)
    assert abs(second['rate'] / first['rate'] - 0.7669156) < 1e-6


def test_same_causal_form_for_distinct_time_tensors():
    eta = sp.symbols('eta', real=True)
    causal = sp.diag(-1, 1)
    axis = sp.Matrix([sp.cosh(eta), sp.sinh(eta)])
    tensor = causal + 2 * axis * axis.T
    assert sp.simplify(tensor.det()) == 1
    norm = (axis.T * tensor.inv() * axis)[0]
    assert sp.cancel((norm - 1).rewrite(sp.exp)) == 0
    assert tensor - 2 * axis * axis.T == causal
    assert tensor.subs(eta, 0) != tensor.subs(eta, 1)
