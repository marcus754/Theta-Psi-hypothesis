#!/usr/bin/env python3
"""Numerical/symbolic sanity checks for Theta–Psi core v0.2.

Checks only algebraic claims that can be tested without assuming the unresolved
dynamics: emergence of a complex structure in the minimal 2D block, the
canonical Lorentzian reflection, inverse/determinant identities, and common
principal-symbol factorization.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def check_complex_structure(rng: np.random.Generator, trials: int = 500) -> dict[str, Any]:
    max_j2_error = 0.0
    max_skew_error = 0.0
    for _ in range(trials):
        omega = float(10 ** rng.uniform(-3, 3))
        a = np.array([[0.0, -omega], [omega, 0.0]])
        j = a / omega
        max_j2_error = max(max_j2_error, float(np.max(np.abs(j @ j + np.eye(2)))))
        max_skew_error = max(max_skew_error, float(np.max(np.abs(a.T + a))))
    return {
        "trials": trials,
        "max_J2_plus_I_error": max_j2_error,
        "max_skew_error": max_skew_error,
        "passed": max(max_j2_error, max_skew_error) < 1e-12,
    }


def random_spd(rng: np.random.Generator, d: int) -> np.ndarray:
    m = rng.normal(size=(d, d))
    return m.T @ m + np.eye(d) * 0.25


def check_lorentz_reflection(
    rng: np.random.Generator, trials: int = 1000, d: int = 4
) -> dict[str, Any]:
    max_inverse_error = 0.0
    max_det_relative_error = 0.0
    signature_failures = 0
    norm_failures = 0

    for _ in range(trials):
        theta = random_spd(rng, d)
        theta_inv = np.linalg.inv(theta)
        current = rng.normal(size=d)
        x = float(current @ theta_inv @ current)
        u_cov = current / np.sqrt(x)
        u_contra = theta_inv @ u_cov

        g = theta - 2.0 * np.outer(u_cov, u_cov)
        g_inv_formula = theta_inv - 2.0 * np.outer(u_contra, u_contra)
        inverse_error = float(np.max(np.abs(g @ g_inv_formula - np.eye(d))))
        max_inverse_error = max(max_inverse_error, inverse_error)

        det_g = float(np.linalg.det(g))
        det_theta = float(np.linalg.det(theta))
        det_relative_error = abs(det_g + det_theta) / max(abs(det_theta), 1e-30)
        max_det_relative_error = max(max_det_relative_error, det_relative_error)

        eig = np.linalg.eigvalsh(g)
        if not (np.sum(eig < -1e-10) == 1 and np.sum(eig > 1e-10) == d - 1):
            signature_failures += 1

        norm = float(u_contra @ g @ u_contra)
        if abs(norm + 1.0) > 1e-10:
            norm_failures += 1

    return {
        "dimension": d,
        "trials": trials,
        "max_inverse_error": max_inverse_error,
        "max_det_relative_error": max_det_relative_error,
        "signature_failures": signature_failures,
        "timelike_norm_failures": norm_failures,
        "passed": (
            max_inverse_error < 1e-9
            and max_det_relative_error < 1e-9
            and signature_failures == 0
            and norm_failures == 0
        ),
    }


def check_principal_factorization(
    rng: np.random.Generator, trials: int = 500, internal_dim: int = 3
) -> dict[str, Any]:
    max_relative_error = 0.0
    for _ in range(trials):
        theta = random_spd(rng, 4)
        theta_inv = np.linalg.inv(theta)
        current = rng.normal(size=4)
        current /= np.sqrt(float(current @ theta_inv @ current))
        u_contra = theta_inv @ current
        g_inv = theta_inv - 2.0 * np.outer(u_contra, u_contra)

        h = random_spd(rng, internal_dim)
        z = float(10 ** rng.uniform(-2, 2))
        k = rng.normal(size=4)
        scalar = float(k @ g_inv @ k)
        symbol = z * h * scalar

        lhs = float(np.linalg.det(symbol))
        rhs = float((z * scalar) ** internal_dim * np.linalg.det(h))
        scale = max(abs(lhs), abs(rhs), 1e-30)
        max_relative_error = max(max_relative_error, abs(lhs - rhs) / scale)

    return {
        "trials": trials,
        "internal_dimension": internal_dim,
        "max_determinant_factorization_relative_error": max_relative_error,
        "passed": max_relative_error < 1e-9,
    }


def main() -> None:
    rng = np.random.default_rng(26062026)
    report = {
        "complex_structure": check_complex_structure(rng),
        "lorentz_reflection": check_lorentz_reflection(rng),
        "principal_factorization": check_principal_factorization(rng),
    }
    report["all_passed"] = all(section["passed"] for section in report.values())

    output = Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_axiom_compression_report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
