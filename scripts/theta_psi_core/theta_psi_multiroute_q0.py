#!/usr/bin/env python3
"""Многомаршрутная проверка кандидата на универсальный q₀.

Маршруты:

  symplectic — коэффициент one-form/симплектики;
  phase — действие, делённое на безразмерный фазовый прирост;
  oscillator — энергия, делённая на угловую частоту;
  detector — действие события, делённое на его фазовый прирост.

Модуль проверяет согласованность маршрутов, но не считает заданные входные
величины доказанными следствиями Θ–Ψ.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def calculate_routes(candidate: dict[str, Any]) -> dict[str, Any]:
    routes: dict[str, dict[str, Any]] = {}

    symplectic = candidate.get("symplectic", {})
    if symplectic.get("c_omega") is None:
        routes["symplectic"] = {"value": None, "status": "unknown"}
    else:
        routes["symplectic"] = {"value": float(symplectic["c_omega"]), "status": "derived_from_one_form"}

    phase = candidate.get("phase", {})
    if phase.get("action_increment") is None or phase.get("phase_increment") in (None, 0):
        routes["phase"] = {"value": None, "status": "unknown"}
    else:
        routes["phase"] = {
            "value": float(phase["action_increment"]) / float(phase["phase_increment"]),
            "status": "derived_from_transition_phase",
        }

    oscillator = candidate.get("oscillator", {})
    if oscillator.get("energy") is None or oscillator.get("angular_frequency") in (None, 0):
        routes["oscillator"] = {"value": None, "status": "unknown"}
    else:
        routes["oscillator"] = {
            "value": float(oscillator["energy"]) / float(oscillator["angular_frequency"]),
            "status": "derived_from_spectrum",
        }

    detector = candidate.get("detector", {})
    if detector.get("event_action") is None or detector.get("phase_increment") in (None, 0):
        routes["detector"] = {"value": None, "status": "unknown"}
    else:
        routes["detector"] = {
            "value": float(detector["event_action"]) / float(detector["phase_increment"]),
            "status": "derived_from_event_map",
        }

    known = [route["value"] for route in routes.values() if route["value"] is not None]
    tolerance = float(candidate.get("relative_tolerance", 1e-10))
    all_known = len(known) == len(routes)
    common = all_known and max(known) - min(known) <= tolerance
    return {
        "routes": routes,
        "all_routes_known": all_known,
        "common_q0": common,
        "q0_value": sum(known) / len(known) if common else None,
        "status": "common_q0_candidate" if common else "routes_incomplete_or_inconsistent",
        "limitations": [
            "route inputs are not yet derived from a complete Θ–Ψ quantum action",
            "matching routes does not identify the numerical observed hbar",
            "unit consistency must be checked before comparing values",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("сопоставляемые_определения_q0.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_multiroute_q0_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: calculate_routes(candidate) for name, candidate in data["candidates"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
