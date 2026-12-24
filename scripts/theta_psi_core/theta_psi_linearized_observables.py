#!/usr/bin/env python3
"""Линеаризованный EFT-слой для вывода наблюдаемых Θ–Ψ.

Это не фундаментальное действие. Карточка задаёт коэффициенты квадратичного
эффективного сектора на выбранном фоне. Из них модуль выводит скорость
тензорной моды и феноменологические слабополевые величины. Неуказанные
коэффициенты остаются неизвестными.

Принятые определения карточки:

  A_T (d_t h)^2 − B_T (grad h)^2
      => c_GW/c = sqrt(B_T/A_T);
  alpha_5
      => gamma − 1 = 2 alpha_5 / (1 − alpha_5);
  alpha_5
      => относительная сила дополнительного скалярного канала = |alpha_5|.

Последние два соотношения являются выбранной линейной феноменологической
параметризацией и не выдаются за универсальные формулы всех Θ–Ψ-моделей.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _number(values: dict[str, Any], name: str) -> float | None:
    value = values.get(name)
    return None if value is None else float(value)


def derive_observables(specification: dict[str, Any]) -> dict[str, Any]:
    coefficients = specification.get("linearized_coefficients") or {}
    a_t = _number(coefficients, "A_T")
    b_t = _number(coefficients, "B_T")
    alpha_5 = _number(coefficients, "alpha_5")
    polarization_count = coefficients.get("extra_polarizations")

    if a_t is None or b_t is None or a_t <= 0 or b_t < 0:
        gw_speed_difference = None
        gw_status = "unknown"
    else:
        gw_speed_difference = math.sqrt(b_t / a_t) - 1.0
        gw_status = "derived"

    if alpha_5 is None or abs(1.0 - alpha_5) < 1e-15:
        gamma_minus_one = None
        fifth_force_strength = None
        scalar_status = "unknown"
    else:
        gamma_minus_one = 2.0 * alpha_5 / (1.0 - alpha_5)
        fifth_force_strength = abs(alpha_5)
        scalar_status = "derived"

    if polarization_count is None:
        polarization_status = "unknown"
    else:
        polarization_status = "derived"

    return {
        "gw_speed_difference": {"value": gw_speed_difference, "status": gw_status},
        "ppn_gamma_minus_one": {"value": gamma_minus_one, "status": scalar_status},
        "fifth_force_strength": {"value": fifth_force_strength, "status": scalar_status},
        "extra_polarizations": {"value": polarization_count, "status": polarization_status},
        "assumptions": [
            "constant background coefficients",
            "quadratic tensor sector with coefficients A_T and B_T",
            "the stated alpha_5 phenomenological scalar-response parameterization",
        ],
    }


def compare_with_contract(derived: dict[str, Any], contract: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, entry in contract.items():
        value = derived.get(name, {}).get("value")
        interval = entry["interval"]
        if value is None:
            status = "unknown"
        elif interval[0] is not None and value < interval[0]:
            status = "fails"
        elif interval[1] is not None and value > interval[1]:
            status = "fails"
        else:
            status = "passes"
        result[name] = {"value": value, "interval": interval, "status": status}
    statuses = [item["status"] for item in result.values()]
    if "fails" in statuses:
        overall = "excluded"
    elif all(status == "passes" for status in statuses):
        overall = "passes_current_contract"
    else:
        overall = "underdetermined"
    return {"checks": result, "overall_status": overall}


def generate_report(branch_report: dict[str, Any], contract: dict[str, Any]) -> dict[str, Any]:
    branches = []
    for branch in branch_report["branches"]:
        specification = branch["specification"]
        derived = derive_observables(specification)
        comparison = compare_with_contract(derived, contract)
        branches.append({"name": specification["name"], "derived": derived, "comparison": comparison})
    return {
        "status": "linearized effective-observable screening",
        "branches": branches,
        "limitations": [
            "This is a quadratic effective parameterization, not a selected fundamental action.",
            "The scalar-response formula is model-dependent and must be replaced when a different EFT basis is chosen.",
            "A local linearized result does not prove global stability or strong-field behavior.",
        ],
    }


def main() -> None:
    from theta_psi_observables import CONTRACT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--branches",
        type=Path,
        default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "рабочие_ветви_отчёт.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_linearized_observables_report.json",
    )
    args = parser.parse_args()
    report = generate_report(json.loads(args.branches.read_text(encoding="utf-8")), CONTRACT)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
