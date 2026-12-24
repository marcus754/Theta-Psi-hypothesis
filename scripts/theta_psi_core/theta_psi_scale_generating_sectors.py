#!/usr/bin/env python3
"""Проверка scale-generating секторов, уже присутствующих в ядре Θ–Ψ.

Используются два кандидата из исходных текстов:

  V(R) = lambda/4 (R^2 - v^2)^2  ->  m_R^2 = lambda v^2;
  E(L) = c2 L + c4/L             ->  L* = sqrt(c4/c2), E* = 2 sqrt(c2 c4).

Модуль проверяет, появляется ли собственный масштаб и может ли комбинация
E* L* быть только кандидатом на действие. Он не отождествляет её с ħ.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def analyze_scale_sector(candidate: dict[str, Any]) -> dict[str, Any]:
    lam = float(candidate["lambda"])
    v = float(candidate["v"])
    c2 = float(candidate["c2"])
    c4 = float(candidate["c4"])
    if lam <= 0 or v <= 0:
        raise ValueError("lambda и v должны быть положительными")
    if c2 <= 0 or c4 <= 0:
        raise ValueError("c2 и c4 должны быть положительными для устойчивого минимума")

    radial_mass = math.sqrt(lam) * v
    defect_size = math.sqrt(c4 / c2)
    defect_energy = 2.0 * math.sqrt(c2 * c4)
    classical_action_candidate = defect_energy * defect_size
    return {
        "vacuum_amplitude": v,
        "radial_mass": radial_mass,
        "defect_size": defect_size,
        "defect_energy": defect_energy,
        "classical_action_candidate_E_times_L": classical_action_candidate,
        "scale_generation": "positive_mass_length_energy_scales_found",
        "action_scale_status": "candidate_not_identified_with_hbar",
        "limitations": [
            "the coefficients lambda, v, c2 and c4 are effective inputs",
            "units are not fixed by this calculation alone",
            "E times L is a classical action candidate, not automatically the quantum of action",
            "finite-energy defect stability still requires the full fluctuation spectrum",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("scale_generating_candidates.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_scale_generating_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {}
    for name, candidate in data["candidates"].items():
        try:
            report[name] = analyze_scale_sector(candidate)
        except ValueError as error:
            report[name] = {"scale_generation": "rejected", "reason": str(error)}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
