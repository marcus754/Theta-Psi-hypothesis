#!/usr/bin/env python3
"""Диагностический каталог конечномерных Θ–Ψ-ветвей.

Модуль не выводит фундаментальное действие. Он проверяет только заданную
конечномерную карточку: кинетическую матрицу, линейные ограничения и набор
главных символов. Это инструмент отбора кандидатов, а не доказательство
гиперболичности полной полевой теории.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BranchSpec:
    name: str
    clock: str
    connection: str
    internal_rank: int | str
    kinetic: tuple[tuple[float, ...], ...]
    constraints: tuple[tuple[float, ...], ...]
    principal_symbols: tuple[tuple[float, float], ...]
    observables: dict[str, float | None] | None = None
    observational_bounds: dict[str, tuple[float | None, float | None]] | None = None
    linearized_coefficients: dict[str, float | int | None] | None = None


def built_in_branches() -> tuple[BranchSpec, ...]:
    """Минимальные диагностические карточки из каталога операторов."""
    return (
        BranchSpec(
            name="A_global_clock_common_cone",
            clock="global constrained mode",
            connection="composite",
            internal_rank=2,
            kinetic=((2.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 3.0)),
            constraints=((0.0, 0.0, 1.0),),
            principal_symbols=((-1.0, 1.0), (-1.0, 1.0)),
            observables={"gw_speed_ratio": 1.0, "ppn_gamma_minus_one": 0.0, "fifth_force_strength": 0.0},
            observational_bounds={
                "gw_speed_ratio": (1.0, 1.0),
                "ppn_gamma_minus_one": (0.0, 0.0),
                "fifth_force_strength": (0.0, 0.0),
            },
        ),
        BranchSpec(
            name="B_local_clock_two_cones",
            clock="local regular mode",
            connection="independent candidate",
            internal_rank=5,
            kinetic=((2.0, 0.0), (0.0, 1.0)),
            constraints=(),
            principal_symbols=((-1.0, 1.0), (-1.0, 0.7)),
            observables={"gw_speed_ratio": None, "ppn_gamma_minus_one": None, "fifth_force_strength": None},
            observational_bounds={
                "gw_speed_ratio": (1.0, 1.0),
                "ppn_gamma_minus_one": (0.0, 0.0),
                "fifth_force_strength": (0.0, 0.0),
            },
        ),
        BranchSpec(
            name="C_degenerate_clock_branch",
            clock="mixed degenerate mode",
            connection="absent",
            internal_rank="variable",
            kinetic=((1.0, 0.0), (0.0, 0.0)),
            constraints=((0.0, 1.0),),
            principal_symbols=((-1.0, 1.0),),
            observables={"gw_speed_ratio": None, "ppn_gamma_minus_one": None, "fifth_force_strength": None},
            observational_bounds={},
        ),
    )


def branch_from_dict(data: dict[str, Any]) -> BranchSpec:
    """Создать карточку из JSON-словаря с базовой проверкой полей."""
    required = {
        "name",
        "clock",
        "connection",
        "internal_rank",
        "kinetic",
        "constraints",
        "principal_symbols",
    }
    missing = sorted(required - data.keys())
    if missing:
        raise ValueError(f"в карточке отсутствуют поля: {', '.join(missing)}")
    return BranchSpec(
        name=str(data["name"]),
        clock=str(data["clock"]),
        connection=str(data["connection"]),
        internal_rank=data["internal_rank"],
        kinetic=tuple(tuple(float(x) for x in row) for row in data["kinetic"]),
        constraints=tuple(tuple(float(x) for x in row) for row in data["constraints"]),
        principal_symbols=tuple(tuple(float(x) for x in row) for row in data["principal_symbols"]),
        observables={str(k): (None if v is None else float(v)) for k, v in data.get("observables", {}).items()},
        observational_bounds={
            str(k): (
                None if value[0] is None else float(value[0]),
                None if value[1] is None else float(value[1]),
            )
            for k, value in data.get("observational_bounds", {}).items()
        },
        linearized_coefficients={
            str(k): (None if v is None else float(v))
            for k, v in data.get("linearized_coefficients", {}).items()
        },
    )


def load_branches(path: Path) -> tuple[BranchSpec, ...]:
    """Загрузить JSON с объектом {"branches": [...]} или списком карточек."""
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data.get("branches") if isinstance(data, dict) else data
    if not isinstance(entries, list) or not entries:
        raise ValueError("JSON должен содержать непустой массив branches")
    return tuple(branch_from_dict(entry) for entry in entries)


def _matrix(values: tuple[tuple[float, ...], ...]) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("матрица должна быть квадратной")
    return matrix


def _constraint_matrix(values: tuple[tuple[float, ...], ...], width: int) -> np.ndarray:
    if not values:
        return np.zeros((0, width), dtype=float)
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != width:
        raise ValueError("число столбцов ограничений должно совпадать с размером кинетической матрицы")
    return matrix


def _cone_label(symbol: tuple[float, float], tol: float = 1e-12) -> str:
    time, space = symbol
    if abs(time) <= tol or abs(space) <= tol:
        return "вырожденный"
    if time * space >= 0:
        return "не-лоренцев"
    return "лоренцев"


def analyze_branch(spec: BranchSpec) -> dict[str, Any]:
    kinetic = _matrix(spec.kinetic)
    constraints = _constraint_matrix(spec.constraints, kinetic.shape[0])
    kinetic_eigenvalues = np.linalg.eigvalsh((kinetic + kinetic.T) / 2.0)
    constraint_rank = int(np.linalg.matrix_rank(constraints, tol=1e-10))
    symbols = [
        {
            "time_coefficient": float(time),
            "space_coefficient": float(space),
            "classification": _cone_label((time, space)),
            "speed_squared": None if abs(time) < 1e-12 else float(-space / time),
        }
        for time, space in spec.principal_symbols
    ]
    speeds = [s["speed_squared"] for s in symbols if s["speed_squared"] is not None]
    common_cone = bool(speeds) and max(speeds) - min(speeds) < 1e-10
    positive_kinetic = bool(np.all(kinetic_eigenvalues > 1e-10))
    degenerate_kinetic = bool(np.any(np.abs(kinetic_eigenvalues) <= 1e-10))
    observables = spec.observables or {}
    bounds = spec.observational_bounds or {}
    observational_checks: dict[str, dict[str, Any]] = {}
    for name, interval in bounds.items():
        value = observables.get(name)
        lower, upper = interval
        if value is None:
            status = "unknown"
        elif lower is not None and value < lower - 1e-12:
            status = "fails"
        elif upper is not None and value > upper + 1e-12:
            status = "fails"
        else:
            status = "passes"
        observational_checks[name] = {
            "value": value,
            "allowed_interval": [lower, upper],
            "status": status,
        }
    known_failures = [name for name, check in observational_checks.items() if check["status"] == "fails"]
    unknown_observables = [name for name, check in observational_checks.items() if check["status"] == "unknown"]
    if not observational_checks:
        observational_status = "no_observational_constraints_declared"
    elif known_failures:
        observational_status = "excluded_by_declared_observation_contract"
    elif unknown_observables:
        observational_status = "not_decidable_with_current_parameters"
    else:
        observational_status = "passes_declared_observation_contract"

    return {
        "specification": asdict(spec),
        "kinetic": {
            "dimension": int(kinetic.shape[0]),
            "eigenvalues": [float(x) for x in kinetic_eigenvalues],
            "rank": int(np.linalg.matrix_rank(kinetic, tol=1e-10)),
            "positive_definite": positive_kinetic,
            "degenerate": degenerate_kinetic,
        },
        "constraints": {
            "count": int(constraints.shape[0]),
            "rank": constraint_rank,
            "independent": constraint_rank == constraints.shape[0],
        },
        "principal_symbol": {
            "symbols": symbols,
            "common_cone": common_cone,
            "multiple_cones": len({s["speed_squared"] for s in symbols}) > 1,
        },
        "observations": {
            "checks": observational_checks,
            "status": observational_status,
        },
        "diagnostic_status": (
            "candidate_requires_constraint_analysis"
            if degenerate_kinetic
            else "candidate_passes_finite_dimensional_sign_checks"
            if positive_kinetic
            else "rejected_by_finite_dimensional_kinetic_sign"
        ),
    }


def generate_report(specs: tuple[BranchSpec, ...] | None = None) -> dict[str, Any]:
    chosen = built_in_branches() if specs is None else specs
    cards = [analyze_branch(spec) for spec in chosen]
    return {
        "status": "finite-dimensional branch diagnostics only",
        "limitations": [
            "The cards do not represent a complete field-theoretic action.",
            "A positive finite-dimensional kinetic matrix does not prove absence of ghosts in the full theory.",
            "Principal-symbol checks use the supplied coefficients and do not prove global well-posedness.",
            "Constraint rank must be recomputed on every background branch.",
        ],
        "branches": cards,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        help="JSON-файл с пользовательскими карточками ветвей",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_branch_catalog_report.json",
    )
    args = parser.parse_args()
    specs = load_branches(args.input) if args.input else None
    report = generate_report(specs)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
