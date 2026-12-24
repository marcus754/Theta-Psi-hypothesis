#!/usr/bin/env python3
"""Проверка цепочки реконструкции универсального квантового масштаба.

Модуль не объявляет найденный масштаб постоянной Планка. Он проверяет
необходимые условия:

1. симплектические формы разных секторов должны быть одной нормировки;
2. переход от симплектики к квантованию должен быть выведен или явно
   отмечен как внешний постулат;
3. размерный масштаб должен быть зафиксирован без простого выбора единиц;
4. все релевантные секторы должны быть связаны одной структурой.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _array(values: list[list[float]]) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("симплектическая матрица должна быть квадратной")
    if not np.allclose(matrix + matrix.T, 0.0, atol=1e-10):
        raise ValueError("симплектическая матрица должна быть кососимметричной")
    return matrix


def relative_scale(omega: np.ndarray, omega0: np.ndarray) -> tuple[float, float]:
    denominator = float(np.sum(omega0 * omega0))
    if denominator <= 0:
        raise ValueError("эталонная форма не должна быть нулевой")
    scale = float(np.sum(omega * omega0) / denominator)
    residual = float(np.linalg.norm(omega - scale * omega0))
    return scale, residual


def analyze_candidate(candidate: dict[str, Any], tolerance: float = 1e-10) -> dict[str, Any]:
    sectors = candidate.get("sectors", [])
    if not sectors:
        raise ValueError("кандидат должен содержать хотя бы один сектор")

    scales: list[float] = []
    residuals: list[float] = []
    sector_results = []
    for sector in sectors:
        omega = _array(sector["omega"])
        omega0 = _array(sector["omega0"])
        if omega.shape != omega0.shape:
            raise ValueError("размеры omega и omega0 должны совпадать")
        scale, residual = relative_scale(omega, omega0)
        scales.append(scale)
        residuals.append(residual)
        sector_results.append({
            "name": sector["name"],
            "relative_scale": scale,
            "shape_residual": residual,
            "same_form": residual <= tolerance,
        })

    common_scale = max(scales) - min(scales) <= tolerance
    same_forms = all(result["same_form"] for result in sector_results)
    connected = bool(candidate.get("all_sectors_connected", False))
    quantum_rule = candidate.get("quantum_rule_status", "missing")
    dimensionless_closure = candidate.get("dimensionless_scale_relation")
    universal_q0_candidate = common_scale and same_forms and connected
    chain_closed = (
        universal_q0_candidate
        and quantum_rule == "derived"
        and dimensionless_closure is not None
    )

    if chain_closed:
        status = "candidate_chain_closed_but_requires_physical_identification"
    elif universal_q0_candidate:
        status = "universal_q0_candidate_only"
    else:
        status = "universal_q0_not_established"

    return {
        "status": status,
        "sectors": sector_results,
        "common_relative_scale": float(np.mean(scales)) if common_scale else None,
        "all_forms_same": same_forms,
        "all_sectors_connected": connected,
        "quantum_rule_status": quantum_rule,
        "dimensionless_scale_relation": dimensionless_closure,
        "universal_q0_candidate": universal_q0_candidate,
        "chain_closed": chain_closed,
        "limitations": [
            "relative_scale is dimensionful before a physical unit system is fixed",
            "a common symplectic factor does not by itself derive the quantum commutator",
            "no numerical identification with observed hbar is made",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).with_name("кандидаты_q0.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_hbar_reconstruction_report.json",
    )
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: analyze_candidate(candidate) for name, candidate in data["candidates"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
