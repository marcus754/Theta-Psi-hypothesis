#!/usr/bin/env python3
"""Связка коэффициентов квадратичного EFT с наблюдаемыми Θ–Ψ.

Базис модуля намеренно минимален и феноменологичен. Он не выбирает
фундаментальное действие, а показывает, как общий набор коэффициентов на
фиксированном фоне превращается в ограничения наблюдений.

Используемые коэффициенты:

  c_Tt — коэффициент квадрата временной производной тензорной моды;
  c_Tx — коэффициент пространственного градиента тензорной моды;
  c_S  — кинетический коэффициент скалярной моды;
  c_mix — смешивание скалярной моды с ньютоновским источником.

На этом уровне:

  A_T = c_Tt;
  B_T = c_Tx;
  alpha_5 = c_mix / c_S;
  N_extra = 1, если скалярная мода регулярна и c_mix != 0, иначе 0.

Эти формулы являются определением выбранного EFT-базиса. Для другого
операторного базиса нужна новая карта, а не молчаливая подмена формул.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from theta_psi_observables import CONTRACT
from theta_psi_linearized_observables import compare_with_contract


def _float_or_none(value: Any) -> float | None:
    return None if value is None else float(value)


def map_coefficients(coefficients: dict[str, Any]) -> dict[str, Any]:
    c_tt = _float_or_none(coefficients.get("c_Tt"))
    c_tx = _float_or_none(coefficients.get("c_Tx"))
    c_s = _float_or_none(coefficients.get("c_S"))
    c_mix = _float_or_none(coefficients.get("c_mix"))

    a_t = c_tt
    b_t = c_tx
    if c_s is None or c_mix is None or c_s <= 0:
        alpha_5 = None
    else:
        alpha_5 = c_mix / c_s

    if c_s is None or c_s <= 0 or c_mix is None:
        extra_polarizations = None
    else:
        extra_polarizations = 1 if abs(c_mix) > 1e-15 else 0

    if a_t is None or b_t is None or a_t <= 0 or b_t < 0:
        gw_speed_difference = None
    else:
        gw_speed_difference = math.sqrt(b_t / a_t) - 1.0

    if alpha_5 is None:
        gamma_minus_one = None
        fifth_force_strength = None
    else:
        gamma_minus_one = 2.0 * alpha_5 / (1.0 - alpha_5) if abs(1.0 - alpha_5) > 1e-15 else None
        fifth_force_strength = abs(alpha_5)

    kinetic_status = "unknown"
    if a_t is not None and b_t is not None and c_s is not None:
        if a_t > 0 and b_t >= 0 and c_s > 0:
            kinetic_status = "regular_signs"
        else:
            kinetic_status = "bad_or_degenerate_signs"

    return {
        "mapped_coefficients": {
            "A_T": a_t,
            "B_T": b_t,
            "alpha_5": alpha_5,
            "extra_polarizations": extra_polarizations,
        },
        "observables": {
            "gw_speed_difference": {"value": gw_speed_difference, "status": "derived" if gw_speed_difference is not None else "unknown"},
            "ppn_gamma_minus_one": {"value": gamma_minus_one, "status": "derived" if gamma_minus_one is not None else "unknown"},
            "fifth_force_strength": {"value": fifth_force_strength, "status": "derived" if fifth_force_strength is not None else "unknown"},
            "extra_polarizations": {"value": extra_polarizations, "status": "derived" if extra_polarizations is not None else "unknown"},
        },
        "kinetic_status": kinetic_status,
    }


def generate_report(data: dict[str, Any]) -> dict[str, Any]:
    branches = []
    for branch in data["branches"]:
        mapped = map_coefficients(branch.get("coefficients", {}))
        comparison = compare_with_contract(mapped["observables"], CONTRACT)
        branches.append({"name": branch["name"], "mapping": mapped, "comparison": comparison})
    return {
        "status": "coefficient-to-observable map in a declared quadratic EFT basis",
        "basis": {
            "c_Tt": "time-derivative coefficient of tensor mode",
            "c_Tx": "spatial-gradient coefficient of tensor mode",
            "c_S": "scalar kinetic coefficient",
            "c_mix": "scalar-source mixing coefficient",
        },
        "branches": branches,
        "limitations": [
            "The operator basis is an effective parameterization, not the fundamental Θ–Ψ action.",
            "The map assumes a fixed constant background and linear perturbations.",
            "The alpha_5 relation is basis-dependent and must be rederived for another basis.",
            "Strong-field and nonlinear observables are not included.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).with_name("коэффициентные_ветви.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_eft_coefficient_map_report.json",
    )
    args = parser.parse_args()
    report = generate_report(json.loads(args.input.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
