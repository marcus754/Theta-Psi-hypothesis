from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).parents[2] / "scripts" / "theta_psi_core"


def load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


clock = load('clock_check', 'theta_psi_clock_sector_check.py')
event = load('event_check', 'theta_psi_detector_event_check.py')
collapse = load('collapse_check', 'theta_psi_collapse_check.py')


def test_clock_series_has_no_time_square():
    r = clock.symbolic_expansion()
    assert r['matches_expected']
    assert r['dot_pi_squared_coefficient'] == '0'


def test_clock_projector_and_metric():
    r = clock.numeric_projector_checks(samples=100, d=4)
    assert r['projector_rank_failures'] == 0
    assert r['metric_signature_failures'] == 0
    assert r['max_projector_null_error'] < 1e-9
    assert r['max_metric_inverse_error'] < 1e-9


def test_event_rate_invariances():
    r = event.invariance_checks(samples=100, n=5)
    assert r['max_weight_normalization_error'] < 1e-12
    assert r['max_global_phase_error'] < 1e-12
    assert r['max_quadratic_scaling_error'] < 1e-10
    assert r['max_orthogonal_additivity_error'] < 1e-10


def test_exponential_race_gives_weights():
    r = event.exponential_race_simulation(trials=100000)
    assert r['max_absolute_error'] < 0.006


def test_theta_exponential_parameterization():
    r = collapse.exp_spd_checks(samples=100, d=4)
    assert r['minimum_eigenvalue_seen'] > 0
    assert r['max_log_eigenvalue_reconstruction_error'] < 1e-10


def test_positive_theta_does_not_by_itself_remove_horizon_limit():
    r = collapse.schwarzschild_wick_example()
    assert r['all_positive_outside_horizon']
    assert r['condition_number_growth'][-1] > r['condition_number_growth'][0]


def test_uniform_escape_bound():
    r = collapse.escape_margin_checks(samples=10000)
    assert r['bound_failures'] == 0
