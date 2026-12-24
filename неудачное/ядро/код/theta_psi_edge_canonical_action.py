#!/usr/bin/env python3
"""Каноническая решёточная схема с независимыми реберными переменными."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def gradient(field: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(field, -1) - np.roll(field, 1)) / (2.0 * dx)


def potential(r: np.ndarray, s: np.ndarray) -> np.ndarray:
    return (r * r - 1.0) ** 2 + 0.5 * s * s + 0.2 * r * s


def action(q: np.ndarray, qdot: np.ndarray, lapse: np.ndarray, shift: np.ndarray, sites: int, dx: float) -> float:
    a, r, s = q.reshape(sites, 3).T
    adot, rdot, sdot = qdot.reshape(sites, 3).T
    ga, gr, gs = gradient(a, dx), gradient(r, dx), gradient(s, dx)
    ua, ur, us = adot - shift * ga, rdot - shift * gr, sdot - shift * gs
    spatial = a**3 * (potential(r, s) + 0.5 * (ga * ga + gr * gr + gs * gs))
    return float(np.sum(-6.0 * a * ua * ua / lapse + a**3 * (ur * ur + us * us) / (2.0 * lapse) - lapse * spatial) * dx)


def momenta(q: np.ndarray, qdot: np.ndarray, lapse: np.ndarray, shift: np.ndarray, sites: int, dx: float) -> np.ndarray:
    a, r, s = q.reshape(sites, 3).T; adot, rdot, sdot = qdot.reshape(sites, 3).T
    ga, gr, gs = gradient(a, dx), gradient(r, dx), gradient(s, dx)
    return np.column_stack([-12.0 * a * (adot - shift * ga) / lapse, a**3 * (rdot - shift * gr) / lapse, a**3 * (sdot - shift * gs) / lapse]).ravel()


def hamiltonian(q: np.ndarray, p: np.ndarray, lapse: np.ndarray, shift: np.ndarray, sites: int, dx: float) -> float:
    a, r, s = q.reshape(sites, 3).T; pa, pr, ps = p.reshape(sites, 3).T
    ga, gr, gs = gradient(a, dx), gradient(r, dx), gradient(s, dx)
    h = -pa * pa / (24.0 * a) + pr * pr / (2.0 * a**3) + ps * ps / (2.0 * a**3) + a**3 * (potential(r, s) + 0.5 * (ga * ga + gr * gr + gs * gs))
    d = pa * ga + pr * gr + ps * gs
    return float(np.sum((lapse * h + shift * d) * dx))


def analyze(sites: int, seed: int = 83) -> dict[str, Any]:
    rng = np.random.default_rng(seed); dx = 2.0 * np.pi / sites
    q = rng.normal(size=3 * sites); q[:sites] = 1.5 + np.abs(q[:sites]); v = rng.normal(size=3 * sites)
    lapse = 1.0 + 0.1 * rng.random(sites); shift = 0.1 * rng.normal(size=sites); p = momenta(q, v, lapse, shift, sites, dx)
    return {"sites": sites, "legendre_residual": abs(float(np.dot(p, v) * dx - action(q, v, lapse, shift, sites, dx) - hamiltonian(q, p, lapse, shift, sites, dx))), "canonical_pairs": 3 * sites, "status": "independent_edge_canonical_action", "limitations": ["реберные переменные пока не связаны с узловыми полями отдельным constraint-мостом", "центральная периодическая производная", "алгебра связей требует отдельного теста"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "результаты" / "theta_psi_edge_canonical_action_report.json"); args = parser.parse_args()
    report = {str(n): analyze(n) for n in (4, 6, 8, 16)}; args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"); print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
