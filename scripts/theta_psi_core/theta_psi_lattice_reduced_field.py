#!/usr/bin/env python3
"""Локальная полевая редукция на периодической пространственной решётке.

Решётка является конечномерным регулятором пространственно-зависимой модели.
Гамильтоновы и импульсные связи берутся из lattice ADM-прототипа. К ним
добавляются gauge-условия, фиксирующие поля a и R. По Якобиану всех связей
строится касательное пространство, после чего вычисляется ограничение
канонической формы. Это проверяет регулярность дискретной редукции; предел
непрерывной теории требует отдельного доказательства.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from theta_psi_lattice_constraint_algebra import constraints, poisson_matrix


def _gradient(function, z: np.ndarray, step: float = 1e-6) -> np.ndarray:
    output = np.zeros((function(z).size, z.size))
    for i in range(z.size):
        plus = z.copy(); minus = z.copy()
        plus[i] += step; minus[i] -= step
        output[:, i] = (function(plus) - function(minus)) / (2.0 * step)
    return output


def _tangent_basis(matrix: np.ndarray, tolerance: float = 1e-8) -> tuple[np.ndarray, int]:
    _, singular_values, vh = np.linalg.svd(matrix, full_matrices=True)
    rank = int(np.sum(singular_values > tolerance))
    return vh[rank:].T, rank


def reduce_lattice(sites: int, seed: int = 17) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    dim = 3 * sites
    z = rng.normal(size=2 * dim)
    z[:sites] = 1.5 + np.abs(z[:sites])
    fields = z[:dim].reshape(sites, 3)
    fields[:, 0] = 1.5 + np.abs(fields[:, 0])

    def all_conditions(x: np.ndarray) -> np.ndarray:
        c = constraints(x, sites)
        f = x[:dim].reshape(sites, 3)
        # a_i = const и R_i = const — локальная gauge-карта.
        gauge_a = f[:, 0] - fields[:, 0]
        gauge_r = f[:, 1] - fields[:, 1]
        return np.concatenate([c, gauge_a, gauge_r])

    jacobian = _gradient(all_conditions, z)
    basis, constraint_rank = _tangent_basis(jacobian)
    omega = np.linalg.inv(poisson_matrix(sites))
    reduced = basis.T @ omega @ basis
    reduced_rank = int(np.linalg.matrix_rank(reduced, tol=1e-7))
    residual = float(np.linalg.norm(jacobian @ basis))
    expected_dimension = 2 * sites
    return {
        "sites": sites,
        "total_phase_dimension": 6 * sites,
        "condition_count": 4 * sites,
        "condition_jacobian_rank": constraint_rank,
        "derived_tangent_dimension": int(basis.shape[1]),
        "expected_physical_dimension": expected_dimension,
        "physical_dimension_matches": basis.shape[1] == expected_dimension,
        "reduced_symplectic_rank": reduced_rank,
        "reduced_symplectic_nondegenerate": reduced_rank == expected_dimension,
        "tangent_residual": residual,
        "gauge_conditions": ["a_i - a_i(reference) = 0", "R_i - R_i(reference) = 0"],
        "status": "lattice_field_reduction_regular" if reduced_rank == expected_dimension else "lattice_field_reduction_singular",
        "limitations": [
            "проверка выполнена на конечной периодической решётке",
            "случайная точка используется для проверки ранга; её точное решение связей ещё не построено",
            "гauge a и R задаёт локальную карту и не доказывает глобальную разрешимость",
            "непрерывный предел и граничные заряды требуют отдельного анализа",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_lattice_reduced_field_report.json")
    args = parser.parse_args()
    report = {str(sites): reduce_lattice(sites, seed=100 + sites) for sites in (4, 6, 8)}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
