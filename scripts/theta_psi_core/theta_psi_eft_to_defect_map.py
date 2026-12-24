#!/usr/bin/env python3
"""Параметризованный мост линейного EFT к дефектному сектору.

Мост задаётся явно:

  A_T = M_theta^2;
  B_T = A_T (1 + eta_gw)^2;
  alpha_5 = beta_5 (v/M_theta)^2;
  scalar_polarization_fraction = beta_pol c4/c2.

Коэффициенты beta_5 и beta_pol не выводятся из первых принципов; они позволяют
отделить реальные наблюдательные ограничения от неизвестной нелинейной связи.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from theta_psi_real_constraint_map import map_real_constraints


def map_defect_to_eft(candidate: dict[str, Any]) -> dict[str, Any]:
    mtheta = float(candidate["M_theta"])
    v = float(candidate["v"])
    c2 = float(candidate["c2"])
    c4 = float(candidate["c4"])
    eta_gw = float(candidate.get("eta_gw", 0.0))
    beta5 = float(candidate.get("beta_5", 1.0))
    beta_pol = float(candidate.get("beta_pol", 1.0))
    alpha5 = beta5 * (v / mtheta) ** 2
    return {
        "A_T": mtheta**2,
        "B_T": mtheta**2 * (1.0 + eta_gw) ** 2,
        "gw_speed_difference": eta_gw,
        "alpha_5": alpha5,
        "gamma_minus_one": 2.0 * alpha5 / (1.0 - alpha5) if abs(1.0 - alpha5) > 1e-15 else None,
        "scalar_polarization_fraction": beta_pol * c4 / c2,
        "radial_mass": (float(candidate["lambda"]) ** 0.5) * v,
        "defect_size": (c4 / c2) ** 0.5,
        "defect_energy": 2.0 * (c2 * c4) ** 0.5,
    }


def compare_to_real_constraints(predicted: dict[str, Any], real_data: dict[str, Any]) -> dict[str, Any]:
    mapped = map_real_constraints(real_data)
    gw_interval = mapped["eft_constraints"]["tensor_speed_squared_B_T_over_A_T"]["interval"]
    alpha_interval = mapped["eft_constraints"]["alpha_5"]["interval"]
    pol_limit = mapped["eft_constraints"]["extra_polarization_energy_limits"]["scalar"]
    gw_sq = (1.0 + predicted["gw_speed_difference"]) ** 2
    return {
        "gw_speed_squared": {"value": gw_sq, "interval": gw_interval, "passes": gw_interval[0] <= gw_sq <= gw_interval[1]},
        "alpha_5": {"value": predicted["alpha_5"], "interval": alpha_interval, "passes": alpha_interval[0] <= predicted["alpha_5"] <= alpha_interval[1]},
        "scalar_polarization_fraction": {"value": predicted["scalar_polarization_fraction"], "upper_bound": pol_limit, "passes": predicted["scalar_polarization_fraction"] <= pol_limit},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("связь_эффективной_теории_с_дефектом.json"))
    parser.add_argument("--real-data", type=Path, default=Path(__file__).with_name("реальные_наблюдения.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_eft_to_defect_map_report.json")
    args = parser.parse_args()
    candidates = json.loads(args.input.read_text(encoding="utf-8"))["candidates"]
    real_data = json.loads(args.real_data.read_text(encoding="utf-8"))
    report = {}
    for name, candidate in candidates.items():
        predicted = map_defect_to_eft(candidate)
        checks = compare_to_real_constraints(predicted, real_data)
        report[name] = {"predicted": predicted, "real_constraint_checks": checks, "bridge_status": "parameterized_not_derived"}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
