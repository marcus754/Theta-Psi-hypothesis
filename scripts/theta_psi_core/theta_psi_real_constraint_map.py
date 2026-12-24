#!/usr/bin/env python3
"""Отображение реальных ограничений на коэффициенты линейного EFT.

GW ограничивает отношение B_T/A_T. Cassini отображается на alpha_5 только
в рамках ранее объявленной феноменологической формулы gamma-1 =
2 alpha_5/(1-alpha_5). Поляризационный результат LIGO/Virgo хранится как
ограничение на энергию дополнительного канала, без ложного отождествления с
числом мод.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def map_real_constraints(data: dict[str, Any]) -> dict[str, Any]:
    obs = data["observations"]
    gw = obs["gw_speed_difference_GW170817"]["value"]
    gw_ratio = [(1.0 + float(gw[0])) ** 2, (1.0 + float(gw[1])) ** 2]

    cassini = obs["ppn_gamma_Cassini"]
    gamma = float(cassini["value"])
    sigma = float(cassini["uncertainty"])
    alpha_low = (gamma - sigma) / (gamma - sigma + 2.0)
    alpha_high = (gamma + sigma) / (gamma + sigma + 2.0)

    pol = obs["gw_extra_polarization_limits"]["value"]
    return {
        "real_inputs": {
            "hbar": obs["hbar_CODATA"],
            "gw": obs["gw_speed_difference_GW170817"],
            "cassini": cassini,
            "polarizations": obs["gw_extra_polarization_limits"],
        },
        "eft_constraints": {
            "tensor_speed_squared_B_T_over_A_T": {
                "interval": gw_ratio,
                "meaning": "линейный тензорный конус",
                "mapping_status": "derived_from_GW_speed_bound",
            },
            "alpha_5": {
                "interval": [alpha_low, alpha_high],
                "meaning": "только в выбранной феноменологической PPN-параметризации",
                "mapping_status": "derived_conditionally_from_Cassini",
            },
            "extra_polarization_energy_limits": {
                "tensor": pol["tensor"],
                "vector": pol["vector"],
                "scalar": pol["scalar"],
                "mapping_status": "external_energy_fraction_bound",
            },
        },
        "not_constrained_directly": ["v", "lambda", "c2", "c4", "c_star"],
        "status": "real_constraints_mapped_to_partial_EFT_coefficients",
        "limitations": [
            "Cassini mapping depends on the declared alpha_5 parameterization",
            "polarization energy bounds do not directly determine the number of propagating modes",
            "defect parameters require a derived strong-field or particle map",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("реальные_наблюдения.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_real_constraint_map_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = map_real_constraints(data)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
