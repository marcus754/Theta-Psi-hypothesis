from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

MODULE_PATH = (Path(__file__).parents[2] / 'scripts' / 'theta_psi_core' / 'theta_psi_universal_propagation_check.py')
spec = importlib.util.spec_from_file_location('tp_universal', MODULE_PATH)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_internal_commutant_is_scalar() -> None:
    assert mod.symbolic_internal_commutant()['passed']


def test_canonical_causalization_is_reflection() -> None:
    result = mod.symbolic_causalization()
    assert result['passed']
    assert result['rank_one_coefficient_beta'] == '-2'


def test_common_cone_factorization() -> None:
    rng = np.random.default_rng(11)
    assert mod.common_cone_trials(rng, trials=100)['passed']


def test_self_clock_obstruction() -> None:
    rng = np.random.default_rng(17)
    result = mod.self_clock_obstruction(rng, trials=100)
    assert result['passed']
    assert result['positive_phase_hessian_failures'] == 0


def test_variable_mass_force_is_orthogonal() -> None:
    rng = np.random.default_rng(23)
    assert mod.variable_mass_force(rng, trials=100)['passed']
