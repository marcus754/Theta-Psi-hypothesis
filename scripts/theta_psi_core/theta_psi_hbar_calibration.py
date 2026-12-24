#!/usr/bin/env python3
"""Обратная калибровка Θ–Ψ по известной постоянной Планка.

Это inverse problem: ħ берётся как измеренный вход, а модуль восстанавливает
требуемый общий коэффициент модели. Результат не называется выводом ħ.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


HBAR_SI = 1.054571817e-34  # J s, exact SI definition of the conventional value


def calibrate_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    action_shape = float(candidate["dimensionless_action_shape"])
    if action_shape <= 0:
        raise ValueError("dimensionless_action_shape должен быть положительным")
    c_star_si = HBAR_SI / action_shape
    defect_action_shape = float(candidate.get("defect_action_shape", action_shape))
    calibrated_defect_action = c_star_si * defect_action_shape
    target_error = calibrated_defect_action - HBAR_SI if defect_action_shape == action_shape else None
    predicted = {
        "oscillator_energy_at_omega": c_star_si * float(candidate.get("omega", 1.0)),
        "phase_action_for_unit_phase": c_star_si,
        "detector_action_for_unit_phase": c_star_si,
    }
    return {
        "hbar_input_SI": HBAR_SI,
        "dimensionless_action_shape": action_shape,
        "calibrated_c_star_SI": c_star_si,
        "calibrated_defect_action_SI": calibrated_defect_action,
        "calibration_error_for_matching_shape_SI": target_error,
        "independent_predictions_after_calibration": predicted,
        "status": "inverse_calibration_not_derivation",
        "limitations": [
            "the measured hbar is used as an input",
            "dimensionless_action_shape must be derived from a fully normalized model to have physical meaning",
            "the calibrated c_star is not a prediction until an independent observable fixes it",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("калибровка_по_hbar.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_hbar_calibration_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: calibrate_candidate(candidate) for name, candidate in data["candidates"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
