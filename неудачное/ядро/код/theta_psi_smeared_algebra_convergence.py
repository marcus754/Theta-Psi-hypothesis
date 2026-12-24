#!/usr/bin/env python3
"""Сглаженные пуассоновы скобки на неоднородном точном фоне.

Сравниваются три дискретных скобки связей с одномерным ADM-ожиданием:
импульс–импульс, импульс–гамильтонова и гамильтонова–гамильтонова. Фон
удовлетворяет дискретным связям точно. Полученный остаток является дефектом
конкретной центральной дискретизации; он не объявляется доказательством
непрерывной алгебры.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from theta_psi_exact_lattice_constraints import exact_constraints, exact_inhomogeneous_state


def _gradient(function, z: np.ndarray, step: float = 1e-6) -> np.ndarray:
    out = np.zeros(z.size)
    for i in range(z.size):
        plus = z.copy(); minus = z.copy()
        plus[i] += step; minus[i] -= step
        out[i] = (function(plus) - function(minus)) / (2.0 * step)
    return out


def _poisson(dim: int) -> np.ndarray:
    j = np.zeros((2 * dim, 2 * dim))
    j[:dim, dim:] = np.eye(dim)
    j[dim:, :dim] = -np.eye(dim)
    return j


def _bracket(f, g, z: np.ndarray, poisson: np.ndarray) -> float:
    return float(_gradient(f, z) @ poisson @ _gradient(g, z))


def analyze_resolution(sites: int) -> dict[str, Any]:
    dx = 2.0 * np.pi / sites
    x = 2.0 * np.pi * np.arange(sites) / sites
    z = exact_inhomogeneous_state(sites)
    dim = 3 * sites
    poisson = _poisson(dim)

    lapse = 1.0 + 0.2 * np.cos(x)
    lapse_2 = 0.8 + 0.15 * np.sin(2.0 * x)
    shift = 0.3 * np.sin(x)
    shift_2 = 0.25 * np.cos(2.0 * x)

    def h_density(y):
        return exact_constraints(y, sites, dx=dx)[:sites]

    def d_density(y):
        return exact_constraints(y, sites, dx=dx)[sites:]

    def H(smear):
        return lambda y: float(np.dot(smear, h_density(y)) * dx)

    def D(smear):
        return lambda y: float(np.dot(smear, d_density(y)) * dx)

    actual_dd = _bracket(D(shift), D(shift_2), z, poisson)
    actual_dh = _bracket(D(shift), H(lapse), z, poisson)
    actual_hh = _bracket(H(lapse), H(lapse_2), z, poisson)

    grad = lambda field: (np.roll(field, -1) - np.roll(field, 1)) / (2.0 * dx)
    expected_dd = float(np.dot(shift * grad(shift_2) - shift_2 * grad(shift), d_density(z)) * dx)
    expected_dh = float(np.dot(shift * grad(lapse), h_density(z)) * dx)
    # Для единичного пространственного масштаба h^xx = 1. В общем случае
    # здесь появится обратная spatial metric.
    expected_hh = float(np.dot(lapse * grad(lapse_2) - lapse_2 * grad(lapse), d_density(z)) * dx)
    actual = np.array([actual_dd, actual_dh, actual_hh])
    expected = np.array([expected_dd, expected_dh, expected_hh])
    return {
        "sites": sites,
        "actual_brackets": actual.tolist(),
        "expected_adm_brackets": expected.tolist(),
        "absolute_defects": np.abs(actual - expected).tolist(),
        "max_absolute_defect": float(np.max(np.abs(actual - expected))),
        "constraint_residual": float(np.max(np.abs(exact_constraints(z, sites, dx=dx)))),
        "status": "smeared_algebra_lattice_diagnostic",
        "limitations": [
            "одномерная периодическая дискретизация",
            "центральная разность не обязана точно сохранять правило произведения",
            "фон точный для связей, но не является общим решением эволюционных уравнений",
            "это не аналитическое доказательство непрерывной ADM-алгебры",
        ],
    }


def convergence_report(sizes: list[int] = [8, 16, 32, 64]) -> dict[str, Any]:
    runs = [analyze_resolution(sites) for sites in sizes]
    errors = np.asarray([item["max_absolute_defect"] for item in runs])
    steps = 2.0 * np.pi / np.asarray(sizes, dtype=float)
    order = float(np.polyfit(np.log(steps), np.log(errors), 1)[0])
    return {
        "resolutions": runs,
        "estimated_defect_order": order,
        "defect_decreases": bool(errors[-1] < errors[0]),
        "status": "convergent_smeared_algebra_diagnostic" if errors[-1] < errors[0] else "nonconvergent_discretization_diagnostic",
        "limitations": [
            "сходимость проверяется на одном семействе сглаживаний и одном точном фоне",
            "непрерывные функции структуры не выведены аналитически",
            "граничные условия ограничены периодическим случаем",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "результаты" / "theta_psi_smeared_algebra_convergence_report.json")
    args = parser.parse_args()
    report = convergence_report()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
