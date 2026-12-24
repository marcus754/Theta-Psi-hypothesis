#!/usr/bin/env python3
"""Каталог реальных наблюдательных ограничений для Θ–Ψ.

Модуль не притворяется, что космологические и PPN-данные напрямую измеряют
параметры дефекта. Он проверяет происхождение данных, единицы и наличие
модельного отображения к параметрам Θ–Ψ.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = ("value", "unit", "source", "source_type", "model_mapping")


def validate_observation(name: str, observation: dict[str, Any]) -> dict[str, Any]:
    missing = [field for field in REQUIRED_FIELDS if field not in observation]
    mapping = observation.get("model_mapping")
    if missing:
        return {"name": name, "status": "invalid_missing_fields", "missing": missing}
    if mapping is None:
        mapping_status = "no_direct_theta_psi_mapping"
    else:
        mapping_status = "mapping_declared_not_derived" if observation.get("mapping_status") != "derived" else "mapping_derived"
    return {
        "name": name,
        "value": observation["value"],
        "unit": observation["unit"],
        "source": observation["source"],
        "source_type": observation["source_type"],
        "mapping_status": mapping_status,
        "model_mapping": mapping,
        "status": "usable_as_external_constraint",
    }


def build_report(data: dict[str, Any]) -> dict[str, Any]:
    entries = [validate_observation(name, value) for name, value in data["observations"].items()]
    return {
        "status": "real_external_constraints_catalogued",
        "observations": entries,
        "direct_theta_psi_parameter_constraints": [
            entry["name"] for entry in entries if entry.get("mapping_status") == "mapping_derived"
        ],
        "underdetermined_theta_psi_parameters": ["v", "lambda", "c2", "c4", "c_star"],
        "limitations": [
            "The catalogued data are real, but no derived map currently connects most of them directly to the defect parameters.",
            "GW170817 constrains propagation-speed deviation, not defect energy or size.",
            "Cassini constrains weak-field PPN gamma, not the microscopic symplectic scale.",
            "The CODATA hbar value is an input calibration in this inverse problem.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("реальные_наблюдения.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_real_observations_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = build_report(data)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
