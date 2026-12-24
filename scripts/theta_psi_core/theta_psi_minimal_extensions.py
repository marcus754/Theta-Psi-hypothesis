#!/usr/bin/env python3
"""Проверка минимальных операторных расширений Θ–Ψ.

Расширения добавляют только два недостающих типа связи: mass-radial coupling
и кинетику дополнительной поляризации. Модуль проверяет симметрию, условную
размерность, число новых мод, знаки, гиперболичность и реальные ограничения.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from theta_psi_real_constraint_map import map_real_constraints


def check_extension(extension: dict[str, Any], real_data: dict[str, Any]) -> dict[str, Any]:
    mtheta = float(extension["M_theta"])
    v = float(extension["v"])
    c2 = float(extension["c2"])
    c4 = float(extension["c4"])
    mass_g = float(extension.get("mass_radial_coupling", 0.0))
    z_scalar = float(extension.get("Z_scalar", 0.0))
    z_tensor = float(extension.get("Z_tensor", 1.0))
    A_t = float(extension.get("A_T", 1.0))
    B_t = float(extension.get("B_T", 1.0))

    beta5 = mtheta * mass_g
    beta_pol = None if z_scalar == 0 else z_scalar / z_tensor
    alpha5 = beta5 * (v / mtheta) ** 2
    gamma_minus_one = 2.0 * alpha5 / (1.0 - alpha5) if abs(1.0 - alpha5) > 1e-15 else None
    scalar_fraction = 0.0 if beta_pol is None else beta_pol * c4 / c2
    real = map_real_constraints(real_data)["eft_constraints"]
    gw_interval = real["tensor_speed_squared_B_T_over_A_T"]["interval"]
    alpha_interval = real["alpha_5"]["interval"]
    scalar_limit = real["extra_polarization_energy_limits"]["scalar"]

    symmetry_ok = bool(extension.get("symmetry_allowed", False))
    dimensions_ok = bool(extension.get("dimensionally_consistent", False))
    extra_modes = 0 if z_scalar == 0 else 1
    ghost_free = A_t > 0 and B_t > 0 and (z_scalar >= 0 and z_tensor > 0)
    hyperbolic = B_t / A_t > 0
    observational = {
        "gw": gw_interval[0] <= B_t / A_t <= gw_interval[1],
        "ppn": gamma_minus_one is not None and alpha_interval[0] <= alpha5 <= alpha_interval[1],
        "polarization": scalar_fraction <= scalar_limit,
    }
    all_observational = all(observational.values())
    structural = symmetry_ok and dimensions_ok and ghost_free and hyperbolic
    accepted = structural and all_observational
    return {
        "derived": {
            "beta_5": beta5,
            "beta_pol": beta_pol,
            "alpha_5": alpha5,
            "gamma_minus_one": gamma_minus_one,
            "scalar_polarization_fraction": scalar_fraction,
            "radial_mass": math.sqrt(float(extension["lambda"])) * v,
            "defect_size": math.sqrt(c4 / c2),
            "defect_energy": 2.0 * math.sqrt(c2 * c4),
        },
        "structural_checks": {
            "symmetry_allowed": symmetry_ok,
            "dimensionally_consistent": dimensions_ok,
            "extra_local_modes": extra_modes,
            "ghost_free_signs": ghost_free,
            "hyperbolic_tensor_sector": hyperbolic,
        },
        "observational_checks": observational,
        "accepted": accepted,
        "status": "accepted_extension" if accepted else "rejected_or_underdetermined_extension",
        "limitations": [
            "symmetry and dimensional flags are supplied by the extension card",
            "the nonlinear field spectrum is not computed here",
            "accepted means compatibility with the declared bridge ansatz, not proof of the extension",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("минимальные_расширения.json"))
    parser.add_argument("--real-data", type=Path, default=Path(__file__).with_name("реальные_наблюдения.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_minimal_extensions_report.json")
    args = parser.parse_args()
    extensions = json.loads(args.input.read_text(encoding="utf-8"))["extensions"]
    real_data = json.loads(args.real_data.read_text(encoding="utf-8"))
    report = {name: check_extension(extension, real_data) for name, extension in extensions.items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
