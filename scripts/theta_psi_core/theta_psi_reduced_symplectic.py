#!/usr/bin/env python3
"""Конечномерная проверка редуцированной симплектики Θ–Ψ.

Входная карточка задаёт каноническую симплектическую форму, линейные связи и
столбцы физического базиса после редукции. Модуль не выбирает фундаментальное
действие: он проверяет только математическую процедуру для уже заданной
ветви.

Для нелинейной полевой теории физический базис и матрица связей должны быть
выведены из действия и фона. Поэтому положительный результат здесь — проверка
алгоритма редукции, а не доказательство полной Θ–Ψ-динамики.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def canonical_form(pairs: int, scale: float = 1.0) -> np.ndarray:
    if pairs <= 0:
        raise ValueError("число канонических пар должно быть положительным")
    omega = np.zeros((2 * pairs, 2 * pairs), dtype=float)
    for i in range(pairs):
        omega[2 * i, 2 * i + 1] = scale
        omega[2 * i + 1, 2 * i] = -scale
    return omega


def _matrix(values: list[list[float]], name: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"{name} должна быть матрицей")
    return matrix


def _nullity(matrix: np.ndarray, tolerance: float = 1e-10) -> int:
    return matrix.shape[1] - int(np.linalg.matrix_rank(matrix, tol=tolerance))


def derive_constraint_surface_basis(
    constraints: np.ndarray, dimension: int, tolerance: float = 1e-10
) -> np.ndarray:
    """Найти ортонормированный базис касательного пространства связей."""
    if constraints.shape[0] == 0:
        return np.eye(dimension)
    _, singular_values, vh = np.linalg.svd(constraints, full_matrices=True)
    rank = int(np.sum(singular_values > tolerance))
    return vh[rank:].T


def reduce_sector(sector: dict[str, Any], tolerance: float = 1e-10) -> dict[str, Any]:
    omega = _matrix(sector["omega"], "omega")
    if omega.shape[0] != omega.shape[1] or not np.allclose(omega + omega.T, 0.0, atol=tolerance):
        raise ValueError("omega должна быть квадратной кососимметричной матрицей")

    raw_constraints = sector.get("constraints", [])
    constraints = (
        np.zeros((0, omega.shape[0]), dtype=float)
        if not raw_constraints
        else _matrix(raw_constraints, "constraints")
    )
    if constraints.size == 0:
        constraints = np.zeros((0, omega.shape[0]))
    if constraints.shape[1] != omega.shape[0]:
        raise ValueError("ограничения должны иметь столько столбцов, сколько координат в omega")

    if "physical_basis" in sector:
        physical_basis = _matrix(sector["physical_basis"], "physical_basis")
        basis_source = "supplied"
    else:
        physical_basis = derive_constraint_surface_basis(constraints, omega.shape[0], tolerance)
        basis_source = "derived_from_constraint_surface"
    if physical_basis.shape[0] != omega.shape[0]:
        raise ValueError("physical_basis должен иметь столько строк, сколько координат в omega")

    constraint_bracket = constraints @ np.linalg.pinv(omega) @ constraints.T
    constraint_rank = int(np.linalg.matrix_rank(constraint_bracket, tol=tolerance))
    constraint_rank_direct = int(np.linalg.matrix_rank(constraints, tol=tolerance))
    second_class = constraint_rank
    first_class = max(0, constraint_rank_direct - second_class)
    physical_constraints_residual = float(np.linalg.norm(constraints @ physical_basis))
    reduced = physical_basis.T @ omega @ physical_basis
    reduced_rank = int(np.linalg.matrix_rank(reduced, tol=tolerance))
    reduced_dimension = reduced.shape[0]
    reduced_nondegenerate = reduced_rank == reduced_dimension and reduced_dimension % 2 == 0

    return {
        "name": sector["name"],
        "phase_dimension_before_reduction": int(omega.shape[0]),
        "constraint_count": int(constraints.shape[0]),
        "constraint_rank": constraint_rank_direct,
        "second_class_rank": second_class,
        "first_class_rank": first_class,
        "constraint_bracket": constraint_bracket.tolist(),
        "physical_basis_dimension": int(physical_basis.shape[1]),
        "physical_basis_source": basis_source,
        "physical_constraints_residual": physical_constraints_residual,
        "reduced_symplectic_form": reduced.tolist(),
        "reduced_rank": reduced_rank,
        "reduced_nondegenerate": reduced_nondegenerate,
    }


def compare_sector_normalizations(
    reduced: dict[str, Any], reference: list[list[float]], tolerance: float = 1e-10
) -> dict[str, Any]:
    omega = np.asarray(reduced["reduced_symplectic_form"], dtype=float)
    omega0 = np.asarray(reference, dtype=float)
    if omega.shape != omega0.shape:
        return {"same_shape": False, "relative_scale": None, "residual": None, "same_normalization": False}
    denominator = float(np.sum(omega0 * omega0))
    raw_scale = float(np.sum(omega * omega0) / denominator) if denominator else None
    scale = abs(raw_scale) if raw_scale is not None else None
    residual = (
        min(
            float(np.linalg.norm(omega - raw_scale * omega0)),
            float(np.linalg.norm(omega + raw_scale * omega0)),
        )
        if raw_scale is not None
        else None
    )
    return {
        "same_shape": True,
        "relative_scale": scale,
        "orientation_sign": None if raw_scale is None or raw_scale == 0 else (1 if raw_scale > 0 else -1),
        "residual": residual,
        "same_normalization": residual is not None and residual <= tolerance,
    }


def analyze_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    sectors = []
    for sector in candidate["sectors"]:
        reduced = reduce_sector(sector)
        normalization = compare_sector_normalizations(reduced, sector["reference_form"])
        sectors.append({**reduced, "normalization": normalization})

    regular = all(sector["reduced_nondegenerate"] for sector in sectors)
    constraints_ok = all(
        sector["physical_constraints_residual"] < 1e-10 for sector in sectors
    )
    normalized = all(
        sector["normalization"]["same_normalization"] for sector in sectors
    )
    scales = [sector["normalization"]["relative_scale"] for sector in sectors]
    common_scale = bool(scales) and max(scales) - min(scales) <= 1e-10 if all(x is not None for x in scales) else False
    universal_candidate = regular and constraints_ok and normalized and common_scale
    return {
        "status": "universal_q0_candidate_from_reduction" if universal_candidate else "reduction_not_sufficient_for_universal_q0",
        "sectors": sectors,
        "all_reduced_forms_nondegenerate": regular,
        "all_constraints_removed": constraints_ok,
        "same_reference_normalization": normalized,
        "common_relative_scale": float(np.mean(scales)) if common_scale else None,
        "universal_q0_candidate": universal_candidate,
        "limitations": [
            "physical_basis is supplied by the card and is not derived from a full field action",
            "finite-dimensional reduction does not prove the field-theoretic constraint algebra",
            "a universal relative scale is not yet the numerical value of hbar",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("карточки_редукции.json"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_reduced_symplectic_report.json",
    )
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: analyze_candidate(candidate) for name, candidate in data["candidates"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
