#!/usr/bin/env python3
"""Пуассоновы скобки связей, полученных из конкретного решёточного действия."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from theta_psi_exact_lattice_constraints import exact_inhomogeneous_state
from theta_psi_lattice_action_system import constraint_densities, gradient


def _numeric_gradient(function, z: np.ndarray) -> np.ndarray:
    out = np.zeros(z.size)
    for i in range(z.size):
        plus, minus = z.copy(), z.copy()
        plus[i] += 1e-6; minus[i] -= 1e-6
        out[i] = (function(plus) - function(minus)) / 2e-6
    return out


def analyze(sites: int) -> dict[str, Any]:
    dx = 2.0 * np.pi / sites
    raw = exact_inhomogeneous_state(sites)
    # Старый решёточный генератор хранит значения по узлам, а новая система
    # действия — блоками по переменным. Приводим фазовую карту к одному
    # каноническому порядку перед вычислением скобок.
    fields = raw[:3 * sites].reshape(sites, 3)
    momenta = raw[3 * sites:].reshape(sites, 3)
    z = np.concatenate([fields[:, 0], fields[:, 1], fields[:, 2], momenta[:, 0], momenta[:, 1], momenta[:, 2]])
    x = 2.0 * np.pi * np.arange(sites) / sites
    lapse = 1.0 + 0.2 * np.cos(x)
    lapse2 = 0.8 + 0.15 * np.sin(2.0 * x)
    shift = 0.3 * np.sin(x)
    dim = 3 * sites
    J = np.zeros((2 * dim, 2 * dim)); J[:dim, dim:] = np.eye(dim); J[dim:, :dim] = -np.eye(dim)

    # constraint_densities получает поля и отдельный вектор импульсов.
    # Для фазовой карты переносим последние 3N компонент в первые блоки
    # канонического вектора импульсов.
    def phase_densities(y):
        momenta = np.concatenate([y[3 * sites:], np.zeros(3 * sites)])
        return constraint_densities(y, momenta, sites, dx)

    def hamiltonian(y):
        return phase_densities(y)[0]

    def momentum(y):
        return phase_densities(y)[1]

    def H2(smear):
        return lambda y: float(np.dot(smear, hamiltonian(y)) * dx)

    def D2(smear):
        return lambda y: float(np.dot(smear, momentum(y)) * dx)

    bracket = lambda f, g: float(_numeric_gradient(f, z) @ J @ _numeric_gradient(g, z))
    actual = np.array([bracket(D2(shift), D2(lapse2)), bracket(D2(shift), H2(lapse)), bracket(H2(lapse), H2(lapse2))])
    h0, d0 = hamiltonian(z), momentum(z)
    expected = np.array([
        np.dot(shift * gradient(lapse2, dx) - lapse2 * gradient(shift, dx), d0) * dx,
        np.dot(shift * gradient(lapse, dx), h0) * dx,
        np.dot(lapse * gradient(lapse2, dx) - lapse2 * gradient(lapse, dx), d0) * dx,
    ])
    return {
        "sites": sites,
        "constraint_residual": float(np.max(np.abs(np.concatenate([h0, d0])))),
        "actual_brackets": actual.tolist(),
        "expected_brackets": expected.tolist(),
        "defects": np.abs(actual - expected).tolist(),
        "mixed_bracket_defect": float(abs(actual[1] - expected[1])),
        "status": "action_derived_bracket_diagnostic",
        "limitations": ["центральная периодическая схема", "непрерывное замыкание не доказано"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "результаты" / "theta_psi_action_derived_brackets_report.json")
    args = parser.parse_args()
    report = {str(n): analyze(n) for n in (8, 16, 32, 64)}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
