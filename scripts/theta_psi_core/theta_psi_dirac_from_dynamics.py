#!/usr/bin/env python3
"""Вывод линейных связей из сингулярной квадратичной динамики.

Карточка задаёт:

  H_v — гессиан по скоростям в лагранжевой части;
  K_H — гессиан квадратичного гамильтониана на фазовом пространстве.

Нулевые направления H_v дают первичные связи. Условие их сохранения во
времени даёт вторичные связи. Оставшиеся первомклассные направления получают
диагностическую координатную gauge-функцию. Это конечномерный Dirac–Bergmann
механизм; он не заменяет полевой вывод из полного действия.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def matrix(values: list[list[float]]) -> np.ndarray:
    return np.asarray(values, dtype=float)


def canonical_poisson(pairs: int) -> np.ndarray:
    j = np.zeros((2 * pairs, 2 * pairs))
    for i in range(pairs):
        j[2 * i, 2 * i + 1] = 1.0
        j[2 * i + 1, 2 * i] = -1.0
    return j


def nullspace(a: np.ndarray, tolerance: float = 1e-10) -> np.ndarray:
    if a.size == 0:
        return np.eye(a.shape[1])
    _, s, vh = np.linalg.svd(a, full_matrices=True)
    rank = int(np.sum(s > tolerance))
    return vh[rank:].T


def independent_rows(rows: np.ndarray, tolerance: float = 1e-10) -> np.ndarray:
    if rows.size == 0:
        return rows.reshape(0, rows.shape[-1] if rows.ndim else 0)
    chosen: list[np.ndarray] = []
    rank = 0
    for row in rows:
        trial = np.asarray(chosen + [row])
        new_rank = int(np.linalg.matrix_rank(trial, tol=tolerance))
        if new_rank > rank:
            chosen.append(row)
            rank = new_rank
    return np.asarray(chosen)


def derive_constraints(sector: dict[str, Any], tolerance: float = 1e-10) -> dict[str, Any]:
    velocity_hessian = matrix(sector["velocity_hessian"])
    hamiltonian_hessian = matrix(sector["hamiltonian_hessian"])
    n = velocity_hessian.shape[0]
    if velocity_hessian.shape != (n, n):
        raise ValueError("velocity_hessian должна быть квадратной")
    if hamiltonian_hessian.shape != (2 * n, 2 * n):
        raise ValueError("hamiltonian_hessian должна иметь размер 2n на 2n")

    null_hessian = nullspace(velocity_hessian, tolerance)
    primary = np.hstack([np.zeros((null_hessian.shape[1], n)), null_hessian.T])
    j = canonical_poisson(n)
    primary_bracket = primary @ j @ primary.T
    left_null = nullspace(primary_bracket.T, tolerance)
    secondary_raw = left_null.T @ primary @ j @ hamiltonian_hessian
    secondary = independent_rows(secondary_raw, tolerance)
    if secondary.size == 0:
        secondary = np.zeros((0, 2 * n))
    all_constraints = independent_rows(np.vstack([primary, secondary]), tolerance)
    total_bracket = all_constraints @ j @ all_constraints.T
    total_rank = int(np.linalg.matrix_rank(total_bracket, tol=tolerance))
    total_constraint_rank = int(np.linalg.matrix_rank(all_constraints, tol=tolerance))
    first_class = max(0, total_constraint_rank - total_rank)

    gauge_rows: list[np.ndarray] = []
    gauge_targets = nullspace(total_bracket, tolerance)
    for target in gauge_targets.T:
        combination = target @ all_constraints
        brackets = combination @ j
        order = np.argsort(-np.abs(brackets))
        for index in order:
            row = np.zeros(2 * n)
            row[index] = 1.0
            if abs(float(brackets[index])) > tolerance:
                gauge_rows.append(row)
                break
    gauge = independent_rows(np.asarray(gauge_rows), tolerance) if gauge_rows else np.zeros((0, 2 * n))
    gauge_bracket = all_constraints @ j @ gauge.T
    gauge_rank = int(np.linalg.matrix_rank(gauge_bracket, tol=tolerance)) if gauge.size else 0
    reduced_phase_dimension = 2 * n - total_constraint_rank - gauge_rank

    return {
        "configuration_dimension": n,
        "velocity_hessian_rank": int(np.linalg.matrix_rank(velocity_hessian, tol=tolerance)),
        "velocity_hessian_nullity": int(null_hessian.shape[1]),
        "primary_constraints": primary.tolist(),
        "primary_constraint_bracket": primary_bracket.tolist(),
        "secondary_constraints": secondary.tolist(),
        "all_constraints": all_constraints.tolist(),
        "all_constraint_bracket_rank": total_rank,
        "all_constraint_rank": total_constraint_rank,
        "first_class_constraint_count": first_class,
        "diagnostic_gauge_conditions": gauge.tolist(),
        "gauge_pair_rank": gauge_rank,
        "reduced_phase_dimension": reduced_phase_dimension,
        "closure_status": "closed_at_linear_quadratic_order",
        "limitations": [
            "constant-coefficient finite-dimensional approximation",
            "secondary constraints are derived only from the supplied quadratic Hamiltonian Hessian",
            "the selected gauge rows are diagnostic and not a physical gauge principle",
            "field-dependent structure functions and boundary constraints are not included",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("динамические_карточки_связей.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_dirac_from_dynamics_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: derive_constraints(card) for name, card in data["sectors"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
