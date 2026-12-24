#!/usr/bin/env python3
"""Скобки взвешенной staggered-гамильтоновой системы."""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from theta_psi_weighted_staggered_action import hamiltonian


def _grad(f, z):
    out = np.zeros(z.size)
    for i in range(z.size):
        p, m = z.copy(), z.copy(); p[i] += 1e-6; m[i] -= 1e-6
        out[i] = (f(p) - f(m)) / 2e-6
    return out


@lru_cache(maxsize=None)
def analyze(sites: int, weight: float = 0.75) -> dict[str, Any]:
    rng = np.random.default_rng(79); dx = 2.0 * np.pi / sites
    q = rng.normal(size=3 * sites); q[:sites] = 1.5 + np.abs(q[:sites]); p = rng.normal(size=3 * sites)
    n1 = 1.0 + 0.1 * rng.random(sites); n2 = 0.9 + 0.1 * rng.random(sites)
    b1 = 0.1 * rng.normal(size=sites); b2 = 0.1 * rng.normal(size=sites)
    z = np.concatenate([q, p]); J = np.zeros((6 * sites, 6 * sites)); J[:3 * sites, 3 * sites:] = np.eye(3 * sites); J[3 * sites:, :3 * sites] = -np.eye(3 * sites)
    H = lambda n: lambda y: hamiltonian(y[:3 * sites], y[3 * sites:], n, np.zeros(sites), sites, dx, weight)
    D = lambda b: lambda y: hamiltonian(y[:3 * sites], y[3 * sites:], np.ones(sites), b, sites, dx, weight) - hamiltonian(y[:3 * sites], y[3 * sites:], np.ones(sites), np.zeros(sites), sites, dx, weight)
    bracket = lambda f, g: float(_grad(f, z) @ J @ _grad(g, z))
    values = [bracket(D(b1), D(b2)), bracket(D(b1), H(n1)), bracket(H(n1), H(n2))]
    return {"sites": sites, "weight": weight, "smeared_brackets": values, "max_absolute_bracket": float(max(abs(x) for x in values)), "status": "weighted_staggered_brackets_computed", "limitations": ["минимальная периодическая решётка", "численная проверка, не аналитическая теорема", "непрерывный предел не проверен"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "результаты" / "theta_psi_weighted_staggered_brackets_report.json"); args = parser.parse_args()
    report = {"2": analyze(2)}; args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"); print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
