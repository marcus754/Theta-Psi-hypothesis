#!/usr/bin/env python3
"""Диагностика дискретной симметрии пространственного переноса."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from theta_psi_edge_canonical_action import hamiltonian


def derivative(field: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(field, -1) - np.roll(field, 1)) / (2.0 * dx)


def _gradient(function, z: np.ndarray) -> np.ndarray:
    out = np.zeros(z.size)
    for i in range(z.size):
        plus, minus = z.copy(), z.copy(); plus[i] += 1e-6; minus[i] -= 1e-6
        out[i] = (function(plus) - function(minus)) / 2e-6
    return out


def analyze(sites: int, seed: int = 97) -> dict[str, Any]:
    rng = np.random.default_rng(seed); dx = 2.0 * np.pi / sites
    q = rng.normal(size=3 * sites); q[:sites] = 1.5 + np.abs(q[:sites]); p = rng.normal(size=3 * sites); z = np.concatenate([q, p])
    def uniform_h(y):
        return hamiltonian(y[:3 * sites], y[3 * sites:], np.ones(sites), np.zeros(sites), sites, dx)
    fields = q.reshape(sites, 3); momenta = p.reshape(sites, 3)
    translated = np.concatenate([np.column_stack([derivative(fields[:, i], dx) for i in range(3)]).ravel(), np.column_stack([derivative(momenta[:, i], dx) for i in range(3)]).ravel()])
    variation = float(_gradient(uniform_h, z) @ translated)
    return {
        "sites": sites,
        "uniform_lapse_translation_variation": variation,
        "absolute_symmetry_defect": abs(variation),
        "status": "discrete_translation_symmetry_tested",
        "limitations": [
            "центральный оператор переноса на фиксированной решётке",
            "проверена глобальная, а не локальная дискретная симметрия",
            "ненулевой дефект означает нарушение непрерывной диффеоморфной симметрии схемой",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "результаты" / "theta_psi_discrete_translation_symmetry_report.json"); args = parser.parse_args()
    report = {str(n): analyze(n) for n in (4, 8, 16)}; args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"); print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
