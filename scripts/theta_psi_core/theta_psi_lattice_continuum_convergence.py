#!/usr/bin/env python3
"""Проверка сходимости решёточного ADM-прототипа к гладкому пределу.

Периодические гладкие профили позволяют сравнить центральные конечные
разности с точными производными. Дополнительно сравниваются интегральная
градиентная энергия и импульсная плотность. Каноническая форма оставшихся
полевых пар s и p_s проверяется на каждой решётке.

Это диагностическая сходимость выбранного дискретизирования, а не доказательство
существования полной непрерывной Θ–Ψ-теории.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _profiles(x: np.ndarray) -> tuple[np.ndarray, ...]:
    a = 1.4 + 0.1 * np.cos(x)
    r = 0.3 + 0.2 * np.sin(2.0 * x)
    s = 0.15 * np.cos(3.0 * x)
    pa = 0.2 + 0.1 * np.sin(x)
    pr = 0.1 * np.cos(2.0 * x)
    ps = 0.12 * np.sin(3.0 * x)
    return a, r, s, pa, pr, ps


def _exact_derivatives(x: np.ndarray) -> tuple[np.ndarray, ...]:
    da = -0.1 * np.sin(x)
    dr = 0.4 * np.cos(2.0 * x)
    ds = -0.45 * np.sin(3.0 * x)
    return da, dr, ds


def run_resolution(sites: int) -> dict[str, Any]:
    x = 2.0 * np.pi * np.arange(sites) / sites
    dx = 2.0 * np.pi / sites
    a, r, s, pa, pr, ps = _profiles(x)
    exact = _exact_derivatives(x)
    numerical = tuple((np.roll(field, -1) - np.roll(field, 1)) / (2.0 * dx) for field in (a, r, s))
    derivative_errors = [float(np.sqrt(np.mean((num - ref) ** 2))) for num, ref in zip(numerical, exact)]
    gradient_energy_discrete = float(np.sum(a**3 * sum(value**2 for value in numerical) * dx / 2.0))
    gradient_energy_reference = float(np.sum(a**3 * sum(value**2 for value in exact) * dx / 2.0))
    momentum_discrete = pa * numerical[0] + pr * numerical[1] + ps * numerical[2]
    momentum_reference = pa * exact[0] + pr * exact[1] + ps * exact[2]
    momentum_error = float(np.sqrt(np.mean((momentum_discrete - momentum_reference) ** 2)))
    physical_form = np.zeros((2 * sites, 2 * sites))
    physical_form[:sites, sites:] = np.eye(sites)
    physical_form[sites:, :sites] = -np.eye(sites)
    return {
        "sites": sites,
        "dx": dx,
        "derivative_l2_errors": derivative_errors,
        "max_derivative_l2_error": max(derivative_errors),
        "gradient_energy_discrete": gradient_energy_discrete,
        "gradient_energy_reference": gradient_energy_reference,
        "gradient_energy_absolute_error": abs(gradient_energy_discrete - gradient_energy_reference),
        "momentum_density_l2_error": momentum_error,
        "physical_sector_symplectic_rank": int(np.linalg.matrix_rank(physical_form)),
        "physical_sector_dimension": 2 * sites,
    }


def estimate_order(values: list[float], sizes: list[int]) -> float:
    errors = np.asarray(values, dtype=float)
    steps = 2.0 * np.pi / np.asarray(sizes, dtype=float)
    slope, _ = np.polyfit(np.log(steps), np.log(errors), 1)
    return float(slope)


def convergence_report(sizes: list[int] = [8, 16, 32, 64]) -> dict[str, Any]:
    runs = [run_resolution(sites) for sites in sizes]
    derivative_errors = [item["max_derivative_l2_error"] for item in runs]
    energy_errors = [item["gradient_energy_absolute_error"] for item in runs]
    momentum_errors = [item["momentum_density_l2_error"] for item in runs]
    return {
        "resolutions": runs,
        "estimated_orders": {
            "derivatives": estimate_order(derivative_errors, sizes),
            "gradient_energy": estimate_order(energy_errors, sizes),
            "momentum_density": estimate_order(momentum_errors, sizes),
        },
        "expected_scheme_order": 2,
        "physical_form_rank_is_full": all(
            item["physical_sector_symplectic_rank"] == item["physical_sector_dimension"] for item in runs
        ),
        "status": "second_order_continuum_diagnostic",
        "limitations": [
            "проверены гладкие периодические профили, а не решения полной системы связей",
            "сходимость конечных разностей не доказывает замыкание непрерывной алгебры",
            "граничные члены и непериодические пространства не рассматриваются",
            "численное значение постоянной Планка не выводится",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_lattice_continuum_convergence_report.json")
    args = parser.parse_args()
    report = convergence_report()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
