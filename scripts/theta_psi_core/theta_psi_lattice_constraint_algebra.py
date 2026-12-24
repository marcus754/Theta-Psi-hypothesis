#!/usr/bin/env python3
"""Диагностика алгебры локальных связей на пространственной решётке."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def constraints(z: np.ndarray, sites: int, dx: float = 1.0) -> np.ndarray:
    fields = z[: 3 * sites].reshape(sites, 3)
    momenta = z[3 * sites :].reshape(sites, 3)
    a, r, s = fields.T
    pa, pr, ps = momenta.T
    grad = lambda x: (np.roll(x, -1) - np.roll(x, 1)) / (2.0 * dx)
    ga, gr, gs = grad(a), grad(r), grad(s)
    potential = 0.25 * (r * r - 1.0) ** 2 + 0.1 * s * s + 0.05 * r * s
    hamiltonian = 0.5 * (pa * pa + pr * pr + ps * ps) + potential + 0.5 * (ga * ga + gr * gr + gs * gs)
    momentum = pa * ga + pr * gr + ps * gs
    return np.concatenate([hamiltonian, momentum])


def poisson_matrix(sites: int) -> np.ndarray:
    dim = 3 * sites
    j = np.zeros((2 * dim, 2 * dim))
    j[:dim, dim:] = np.eye(dim)
    j[dim:, :dim] = -np.eye(dim)
    return j


def gradient(function, z: np.ndarray, step: float = 1e-6) -> np.ndarray:
    output = np.zeros((function(z).size, z.size))
    for i in range(z.size):
        plus = z.copy(); minus = z.copy()
        plus[i] += step; minus[i] -= step
        output[:, i] = (function(plus) - function(minus)) / (2.0 * step)
    return output


def sample_algebra(sites: int, samples: int = 8, seed: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    j = poisson_matrix(sites)
    values = []
    brackets = []
    ranks = []
    antisymmetry = []
    for _ in range(samples):
        z = rng.normal(size=6 * sites)
        z[:sites] = 1.5 + np.abs(z[:sites])
        fn = lambda x: constraints(x, sites)
        c = fn(z)
        a = gradient(fn, z)
        bracket = a @ j @ a.T
        values.append(c)
        brackets.append(bracket)
        ranks.append(int(np.linalg.matrix_rank(a, tol=1e-7)))
        antisymmetry.append(float(np.linalg.norm(bracket + bracket.T)))

    c_values = np.asarray(values)
    bracket_values = np.asarray(brackets)
    closure_residuals = []
    for i in range(2 * sites):
        for k in range(2 * sites):
            target = bracket_values[:, i, k]
            coefficients, *_ = np.linalg.lstsq(c_values, target, rcond=None)
            fit = c_values @ coefficients
            closure_residuals.append(float(np.linalg.norm(target - fit) / max(np.linalg.norm(target), 1e-12)))
    return {
        "sites": sites,
        "samples": samples,
        "constraint_count": 2 * sites,
        "gradient_ranks": ranks,
        "minimum_gradient_rank": min(ranks),
        "maximum_bracket_antisymmetry_error": max(antisymmetry),
        "maximum_closure_fit_residual": max(closure_residuals),
        "mean_closure_fit_residual": float(np.mean(closure_residuals)),
        "closure_test": "diagnostic_fit_not_a_continuum_theorem",
    }


def convergence(sizes: list[int]) -> list[dict[str, Any]]:
    return [sample_algebra(sites, seed=100 + sites) for sites in sizes]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_lattice_constraint_algebra_report.json")
    args = parser.parse_args()
    report = {"lattice_runs": convergence([4, 6, 8]), "limitations": [
        "finite periodic lattice and finite-difference derivatives",
        "closure is tested by a sample fit, not proved analytically",
        "no boundary or continuum structure functions are included",
    ]}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
