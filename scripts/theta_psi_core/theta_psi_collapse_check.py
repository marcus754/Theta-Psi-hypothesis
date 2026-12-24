#!/usr/bin/env python3
"""Algebraic/numeric checks for global clock positivity and collapse module 23."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).parents[2] / 'results' / 'theta_psi_core' / 'theta_psi_collapse_report.json'


def exp_spd_checks(samples: int = 1000, d: int = 4) -> dict:
    rng = np.random.default_rng(2323)
    min_eig = float('inf')
    max_reconstruction_error = 0.0
    for _ in range(samples):
        q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        k = rng.uniform(-4.0, 4.0, size=d)
        theta = q @ np.diag(np.exp(2 * k)) @ q.T
        eig = np.linalg.eigvalsh(theta)
        min_eig = min(min_eig, float(eig.min()))
        # Recover logarithmic eigenvalues up to ordering.
        rec = np.sort(0.5 * np.log(eig))
        max_reconstruction_error = max(max_reconstruction_error, float(np.max(np.abs(rec - np.sort(k)))))
    return {
        'samples': samples,
        'minimum_eigenvalue_seen': min_eig,
        'max_log_eigenvalue_reconstruction_error': max_reconstruction_error,
    }


def schwarzschild_wick_example() -> dict:
    rs = 1.0
    radii = np.array([10.0, 3.0, 1.5, 1.1, 1.01, 1.001]) * rs
    f = 1.0 - rs / radii
    theta_t = f
    theta_r = 1.0 / f
    return {
        'r_over_rs': (radii / rs).tolist(),
        'theta_time_eigenvalue': theta_t.tolist(),
        'theta_radial_eigenvalue': theta_r.tolist(),
        'all_positive_outside_horizon': bool(np.all(theta_t > 0) and np.all(theta_r > 0)),
        'condition_number_growth': (theta_r / theta_t).tolist(),
    }


def escape_margin_checks(samples: int = 100000) -> dict:
    rng = np.random.default_rng(2307)
    eps = 0.15
    N = rng.uniform(0.2, 3.0, size=samples)
    A = rng.uniform(0.4, 4.0, size=samples)
    # Spherical shift condition beta <= (1-eps) N/A.
    beta = rng.uniform(-2.0, 1.0 - eps, size=samples) * (N / A)
    c_out = -beta + N / A
    lower_bound = eps * N / A
    failures = int(np.sum(c_out + 1e-14 < lower_bound))
    return {
        'samples': samples,
        'epsilon': eps,
        'minimum_outgoing_speed': float(c_out.min()),
        'minimum_theoretical_margin': float(lower_bound.min()),
        'bound_failures': failures,
    }


def finite_redshift_checks(samples: int = 100000) -> dict:
    rng = np.random.default_rng(2311)
    Nmin, Nmax = 0.03, 2.5
    emit = rng.uniform(Nmin, Nmax, size=samples)
    obs = rng.uniform(Nmin, Nmax, size=samples)
    ratio = obs / emit
    return {
        'N_min': Nmin,
        'N_max': Nmax,
        'maximum_ratio_seen': float(ratio.max()),
        'theoretical_upper_bound': Nmax / Nmin,
        'violations': int(np.sum(ratio > Nmax / Nmin + 1e-12)),
    }


def main() -> None:
    report = {
        'module': '23_global_clock_positivity_and_collapse',
        'exponential_spd_parameterization': exp_spd_checks(),
        'positive_theta_horizon_counterexample': schwarzschild_wick_example(),
        'uniform_escape_margin': escape_margin_checks(),
        'finite_redshift_bound': finite_redshift_checks(),
    }
    report['all_checks_passed'] = bool(
        report['exponential_spd_parameterization']['minimum_eigenvalue_seen'] > 0
        and report['exponential_spd_parameterization']['max_log_eigenvalue_reconstruction_error'] < 1e-9
        and report['positive_theta_horizon_counterexample']['all_positive_outside_horizon']
        and report['uniform_escape_margin']['bound_failures'] == 0
        and report['finite_redshift_bound']['violations'] == 0
    )
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
