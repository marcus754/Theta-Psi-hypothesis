#!/usr/bin/env python3
"""Staggered-действие с взвешенным узловым размещением."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


WEIGHT = 0.75


def weighted_edge(field: np.ndarray, weight: float = WEIGHT) -> np.ndarray:
    return weight * field + (1.0 - weight) * np.roll(field, -1)


def edge_gradient(field: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(field, -1) - field) / dx


def potential(r: np.ndarray, s: np.ndarray) -> np.ndarray:
    return (r * r - 1.0) ** 2 + 0.5 * s * s + 0.2 * r * s


def action(q: np.ndarray, qdot: np.ndarray, lapse: np.ndarray, shift: np.ndarray, sites: int, dx: float, weight: float = WEIGHT) -> float:
    fields = q.reshape(sites, 3); speeds = qdot.reshape(sites, 3)
    a, r, s = fields.T; adot, rdot, sdot = speeds.T
    ae, re, se = (weighted_edge(x, weight) for x in (a, r, s))
    Na = weighted_edge(lapse, weight)
    ua = weighted_edge(adot, weight) - shift * edge_gradient(a, dx)
    ur = weighted_edge(rdot, weight) - shift * edge_gradient(r, dx)
    us = weighted_edge(sdot, weight) - shift * edge_gradient(s, dx)
    ga, gr, gs = edge_gradient(a, dx), edge_gradient(r, dx), edge_gradient(s, dx)
    spatial = ae**3 * (potential(re, se) + 0.5 * (ga * ga + gr * gr + gs * gs))
    density = -6.0 * ae * ua * ua / Na + ae**3 * (ur * ur + us * us) / (2.0 * Na) - Na * spatial
    return float(np.sum(density) * dx)


def momenta(q: np.ndarray, qdot: np.ndarray, lapse: np.ndarray, shift: np.ndarray, sites: int, dx: float, weight: float = WEIGHT) -> np.ndarray:
    out = np.zeros(3 * sites)
    for i in range(3 * sites):
        plus, minus = qdot.copy(), qdot.copy(); plus[i] += 1e-6; minus[i] -= 1e-6
        out[i] = (action(q, plus, lapse, shift, sites, dx, weight) - action(q, minus, lapse, shift, sites, dx, weight)) / 2e-6
    return out


def kinetic_matrix(q: np.ndarray, lapse: np.ndarray, shift: np.ndarray, sites: int, dx: float, weight: float = WEIGHT) -> np.ndarray:
    zero = np.zeros(3 * sites); base = momenta(q, zero, lapse, shift, sites, dx, weight)
    matrix = np.zeros((3 * sites, 3 * sites))
    for i in range(3 * sites):
        v = zero.copy(); v[i] = 1e-5
        matrix[:, i] = (momenta(q, v, lapse, shift, sites, dx, weight) - base) / 1e-5
    return matrix


def hamiltonian(q: np.ndarray, p: np.ndarray, lapse: np.ndarray, shift: np.ndarray, sites: int, dx: float, weight: float = WEIGHT) -> float:
    matrix = kinetic_matrix(q, lapse, shift, sites, dx, weight)
    offset = momenta(q, np.zeros(3 * sites), lapse, shift, sites, dx, weight)
    velocity = np.linalg.solve(matrix, p - offset)
    return float(np.dot(p, velocity) - action(q, velocity, lapse, shift, sites, dx, weight))


def analyze(sites: int, weight: float = WEIGHT, seed: int = 71) -> dict[str, Any]:
    rng = np.random.default_rng(seed); dx = 2.0 * np.pi / sites
    q = rng.normal(size=3 * sites); q[:sites] = 1.5 + np.abs(q[:sites])
    v = rng.normal(size=3 * sites); lapse = 1.0 + 0.15 * rng.random(sites); shift = 0.1 * rng.normal(size=sites)
    p = momenta(q, v, lapse, shift, sites, dx, weight)
    matrix = kinetic_matrix(q, lapse, shift, sites, dx, weight)
    velocity = np.linalg.solve(matrix, p - momenta(q, np.zeros(3 * sites), lapse, shift, sites, dx, weight))
    residual = abs(float(np.dot(p, velocity) - action(q, velocity, lapse, shift, sites, dx, weight) - hamiltonian(q, p, lapse, shift, sites, dx, weight)))
    return {
        "sites": sites, "weight": weight, "kinetic_rank": int(np.linalg.matrix_rank(matrix, tol=1e-7)),
        "kinetic_dimension": 3 * sites, "legendre_residual": residual,
        "regular": int(np.linalg.matrix_rank(matrix, tol=1e-7)) == 3 * sites,
        "status": "weighted_staggered_action_regular" if int(np.linalg.matrix_rank(matrix, tol=1e-7)) == 3 * sites else "weighted_staggered_action_singular",
        "limitations": ["периодическое кольцо", "пуассоновы скобки ещё требуют отдельной проверки", "вес 0,75 пока кандидатный параметр"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "результаты" / "theta_psi_weighted_staggered_action_report.json"); args = parser.parse_args()
    report = {str(n): analyze(n) for n in (4, 6, 8, 16)}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"); print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
