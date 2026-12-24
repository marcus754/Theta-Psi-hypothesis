#!/usr/bin/env python3
"""Скобки независимой реберной канонической схемы."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from theta_psi_edge_canonical_action import gradient, hamiltonian, potential


def _grad(f, z):
    out = np.zeros(z.size)
    for i in range(z.size):
        p, m = z.copy(), z.copy(); p[i] += 1e-6; m[i] -= 1e-6
        out[i] = (f(p) - f(m)) / 2e-6
    return out


def analyze(sites: int, seed: int = 89) -> dict[str, Any]:
    rng = np.random.default_rng(seed); dx = 2.0 * np.pi / sites
    q = rng.normal(size=3 * sites); q[:sites] = 1.5 + np.abs(q[:sites]); p = rng.normal(size=3 * sites)
    n1 = 1.0 + 0.1 * rng.random(sites); n2 = 0.9 + 0.1 * rng.random(sites); b1 = 0.1 * rng.normal(size=sites); b2 = 0.1 * rng.normal(size=sites)
    z = np.concatenate([q, p]); J = np.zeros((6 * sites, 6 * sites)); J[:3 * sites, 3 * sites:] = np.eye(3 * sites); J[3 * sites:, :3 * sites] = -np.eye(3 * sites)
    H = lambda n: lambda y: hamiltonian(y[:3 * sites], y[3 * sites:], n, np.zeros(sites), sites, dx)
    D = lambda b: lambda y: hamiltonian(y[:3 * sites], y[3 * sites:], np.ones(sites), b, sites, dx) - hamiltonian(y[:3 * sites], y[3 * sites:], np.ones(sites), np.zeros(sites), sites, dx)
    bracket = lambda f, g: float(_grad(f, z) @ J @ _grad(g, z))
    actual = np.array([bracket(D(b1), D(b2)), bracket(D(b1), H(n1)), bracket(H(n1), H(n2))])
    a, r, s = q.reshape(sites, 3).T; pa, pr, ps = p.reshape(sites, 3).T; d = pa * gradient(a, dx) + pr * gradient(r, dx) + ps * gradient(s, dx)
    expected = np.array([np.dot(b1 * gradient(b2, dx) - b2 * gradient(b1, dx), d) * dx, np.nan, np.dot(n1 * gradient(n2, dx) - n2 * gradient(n1, dx), d) * dx])
    return {"sites": sites, "actual_brackets": actual.tolist(), "expected_DD_and_HH": expected.tolist(), "status": "independent_edge_brackets_computed", "limitations": ["смешанная ожидаемая правая часть требует точной дискретной плотности lapse", "результат относится к периодической центральной схеме", "непрерывное замыкание не доказано"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "результаты" / "theta_psi_edge_canonical_brackets_report.json"); args = parser.parse_args()
    report = {str(n): analyze(n) for n in (4, 8, 16)}; args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"); print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
