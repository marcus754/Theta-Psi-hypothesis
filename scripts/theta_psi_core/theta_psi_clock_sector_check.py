#!/usr/bin/env python3
"""Symbolic/numeric checks for Theta-Psi clock-sector module 21."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import sympy as sp

OUT = Path(__file__).parents[2] / 'results' / 'theta_psi_core' / 'theta_psi_clock_sector_report.json'


def symbolic_expansion() -> dict:
    eps, omega, a, b = sp.symbols('eps omega a b', positive=True, real=True)
    X = (omega + eps * a) ** 2 + eps**2 * b
    series = sp.series(sp.sqrt(X), eps, 0, 3).removeO().expand()
    coeff_a2 = sp.expand(series).coeff(eps, 2).coeff(a, 2)
    expected = omega + eps * a + eps**2 * b / (2 * omega)
    return {
        'series': str(sp.simplify(series)),
        'matches_expected': bool(sp.simplify(series - expected) == 0),
        'dot_pi_squared_coefficient': str(sp.simplify(coeff_a2)),
    }


def random_spd(rng: np.random.Generator, d: int) -> np.ndarray:
    a = rng.normal(size=(d, d))
    return a.T @ a + np.eye(d)


def numeric_projector_checks(samples: int = 1000, d: int = 4) -> dict:
    rng = np.random.default_rng(2121)
    max_null_error = 0.0
    max_metric_inverse_error = 0.0
    rank_failures = 0
    signature_failures = 0
    min_positive_projector_eig = float('inf')

    for _ in range(samples):
        theta_cov = random_spd(rng, d)
        theta_inv = np.linalg.inv(theta_cov)
        w = rng.normal(size=d)
        while np.linalg.norm(w) < 1e-10:
            w = rng.normal(size=d)
        X = float(w @ theta_inv @ w)
        U = theta_inv @ w / np.sqrt(X)
        P = theta_inv - np.outer(U, U)
        null_err = np.linalg.norm(P @ w)
        max_null_error = max(max_null_error, null_err)
        eigP = np.linalg.eigvalsh(P)
        rank = np.linalg.matrix_rank(P, tol=1e-9)
        if rank != d - 1:
            rank_failures += 1
        pos = eigP[eigP > 1e-9]
        if len(pos):
            min_positive_projector_eig = min(min_positive_projector_eig, float(pos.min()))

        u_cov = w / np.sqrt(X)
        g_cov = theta_cov - 2 * np.outer(u_cov, u_cov)
        g_inv_formula = theta_inv - 2 * np.outer(U, U)
        inv_err = np.linalg.norm(g_cov @ g_inv_formula - np.eye(d))
        max_metric_inverse_error = max(max_metric_inverse_error, inv_err)
        eigg = np.linalg.eigvalsh(g_cov)
        if not (np.sum(eigg < -1e-9) == 1 and np.sum(eigg > 1e-9) == d - 1):
            signature_failures += 1

    return {
        'samples': samples,
        'dimension': d,
        'max_projector_null_error': max_null_error,
        'projector_rank_failures': rank_failures,
        'min_positive_projector_eigenvalue': min_positive_projector_eig,
        'max_metric_inverse_error': max_metric_inverse_error,
        'metric_signature_failures': signature_failures,
    }


def main() -> None:
    report = {
        'module': '21_clock_sector_and_reduced_dynamics',
        'symbolic_expansion': symbolic_expansion(),
        'numeric_projector_checks': numeric_projector_checks(),
    }
    report['all_checks_passed'] = bool(
        report['symbolic_expansion']['matches_expected']
        and report['symbolic_expansion']['dot_pi_squared_coefficient'] == '0'
        and report['numeric_projector_checks']['projector_rank_failures'] == 0
        and report['numeric_projector_checks']['metric_signature_failures'] == 0
        and report['numeric_projector_checks']['max_projector_null_error'] < 1e-9
        and report['numeric_projector_checks']['max_metric_inverse_error'] < 1e-9
    )
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
