#!/usr/bin/env python3
"""Вывод относительного c_Omega из инвариантов Θ и Ψ.

Модуль не выбирает единственную функцию связи. Он проверяет объявленный
инвариантный EFT-ансатц:

  c_Omega = c_* I_psi^a I_trace^b I_det^c,

где c_* — общий размерный масштаб действия, а показатели a,b,c остаются
параметрами операторного базиса. Поэтому модуль может вывести относительные
нормировки секторов, но не численное значение ħ.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def invariants(theta: list[list[float]], psi: list[float]) -> dict[str, float]:
    theta_matrix = np.asarray(theta, dtype=float)
    if theta_matrix.ndim != 2 or theta_matrix.shape[0] != theta_matrix.shape[1]:
        raise ValueError("Theta должна быть квадратной")
    eigenvalues = np.linalg.eigvalsh(theta_matrix)
    if np.any(eigenvalues <= 0):
        raise ValueError("Theta должна быть положительно определённой")
    psi_vector = np.asarray(psi, dtype=float)
    if psi_vector.size == 0:
        raise ValueError("Psi не должен быть пустым")
    return {
        "I_psi": float(psi_vector @ psi_vector),
        "I_theta_trace": float(np.trace(theta_matrix) / theta_matrix.shape[0]),
        "I_theta_det_root": float(np.linalg.det(theta_matrix) ** (1.0 / theta_matrix.shape[0])),
    }


def relative_c_omega(
    values: dict[str, float], exponents: dict[str, float]
) -> float:
    result = 1.0
    for name in ("I_psi", "I_theta_trace", "I_theta_det_root"):
        exponent = float(exponents.get(name, 0.0))
        if values[name] <= 0:
            raise ValueError(f"инвариант {name} должен быть положительным")
        result *= values[name] ** exponent
    return float(result)


def analyze_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    exponents = candidate.get("exponents", {})
    sectors = []
    for sector in candidate["sectors"]:
        values = invariants(sector["theta"], sector["psi"])
        relative = relative_c_omega(values, exponents)
        sectors.append({"name": sector["name"], "invariants": values, "relative_c_Omega": relative})
    scales = [sector["relative_c_Omega"] for sector in sectors]
    common = max(scales) - min(scales) <= 1e-10 if scales else False
    return {
        "exponents": exponents,
        "sectors": sectors,
        "common_relative_c_Omega": common,
        "c_star_status": "undetermined_common_dimensionful_scale",
        "hbar_status": "not_derived",
        "limitations": [
            "the exponent set is an EFT ansatz, not a theorem from P1–P4",
            "c_* remains a free common dimensionful scale",
            "relative c_Omega equality does not derive the quantum transition",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("инвариантные_карточки_cOmega.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_comega_invariant_map_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: analyze_candidate(candidate) for name, candidate in data["candidates"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
