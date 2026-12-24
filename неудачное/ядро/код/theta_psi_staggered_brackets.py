#!/usr/bin/env python3
"""Диагностика скобок гамильтоновой и shift-связи staggered-схемы."""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from theta_psi_staggered_hamiltonian import hamiltonian


def _gradient(function, z: np.ndarray) -> np.ndarray:
    out = np.zeros(z.size)
    for i in range(z.size):
        plus, minus = z.copy(), z.copy()
        plus[i] += 1e-6; minus[i] -= 1e-6
        out[i] = (function(plus) - function(minus)) / 2e-6
    return out


@lru_cache(maxsize=None)
def analyze(sites: int, seed: int = 61) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    dx = 2.0 * np.pi / sites
    q = rng.normal(size=3 * sites); q[:sites] = 1.5 + np.abs(q[:sites])
    p = rng.normal(size=3 * sites)
    lapse = 1.0 + 0.15 * rng.random(sites)
    lapse2 = 0.9 + 0.1 * rng.random(sites)
    shift = 0.1 * rng.normal(size=sites)
    shift2 = 0.1 * rng.normal(size=sites)
    J = np.zeros((6 * sites, 6 * sites)); J[:3 * sites, 3 * sites:] = np.eye(3 * sites); J[3 * sites:, :3 * sites] = -np.eye(3 * sites)
    H = lambda sm: lambda y: hamiltonian(y[:3 * sites], y[3 * sites:], sm, np.zeros(sites), sites, dx)
    D = lambda sm: lambda y: hamiltonian(y[:3 * sites], y[3 * sites:], np.ones(sites), sm, sites, dx) - hamiltonian(y[:3 * sites], y[3 * sites:], np.ones(sites), np.zeros(sites), sites, dx)
    z = np.concatenate([q, p])
    bracket = lambda f, g: float(_gradient(f, z) @ J @ _gradient(g, z))
    values = [bracket(D(shift), D(shift2)), bracket(D(shift), H(lapse)), bracket(H(lapse), H(lapse2))]
    return {
        "sites": sites,
        "smeared_brackets": values,
        "max_absolute_bracket": float(max(abs(value) for value in values)),
        "status": "staggered_brackets_computed",
        "limitations": [
            "сравнение выполнено на случайной фазовой точке",
            "локальная форма shift-связи ещё не выведена аналитически",
            "числа скобок сами по себе не доказывают замыкание ADM-алгебры",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "результаты" / "theta_psi_staggered_brackets_report.json")
    args = parser.parse_args()
    report = {"2": analyze(2)}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
