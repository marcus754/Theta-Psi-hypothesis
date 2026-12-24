#!/usr/bin/env python3
"""Вывод bridge-коэффициентов из явно заявленных операторов действия.

beta_5 возникает только если действие содержит связь массы материи с
радиальной модой. beta_pol возникает только если действие содержит отдельный
оператор кинетики дополнительной поляризации. При отсутствии соответствующего
оператора коэффициент остаётся неизвестным.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def derive_bridge_coefficients(action: dict[str, Any]) -> dict[str, Any]:
    mass = action.get("matter_mass_function")
    polarization = action.get("extra_polarization_operator")

    if mass is None or mass.get("d_log_m_dR_at_v") is None:
        beta5 = None
        beta5_status = "undetermined_missing_mass_radial_coupling"
    else:
        beta5 = float(mass["M_theta"]) * float(mass["d_log_m_dR_at_v"])
        beta5_status = "derived_from_action_mass_coupling"

    if polarization is None or polarization.get("Z_scalar") is None or polarization.get("Z_tensor") in (None, 0):
        beta_pol = None
        beta_pol_status = "undetermined_missing_polarization_operator"
    else:
        beta_pol = float(polarization["Z_scalar"]) / float(polarization["Z_tensor"])
        beta_pol_status = "derived_from_action_kinetic_ratio"

    return {
        "beta_5": beta5,
        "beta_5_status": beta5_status,
        "beta_pol": beta_pol,
        "beta_pol_status": beta_pol_status,
        "required_missing_operators": [
            name for name, value in (
                ("matter mass–radial coupling", beta5),
                ("extra polarization kinetic operator", beta_pol),
            ) if value is None
        ],
        "status": "bridge_partially_derived" if beta5 is not None or beta_pol is not None else "bridge_not_derived",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("карточки_bridge_операторов.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_bridge_from_action_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: derive_bridge_coefficients(action) for name, action in data["actions"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
