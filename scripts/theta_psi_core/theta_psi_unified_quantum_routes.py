#!/usr/bin/env python3
"""Единый квантовый EFT для четырёх маршрутов q₀.

Относительная нормировка строится из инвариантов Θ и Ψ. Один общий c_star
затем проходит через фазу, осциллятор и детектор. Если c_star не задан,
модуль специально оставляет абсолютный q₀ неизвестным.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from theta_psi_comega_invariant_map import invariants, relative_c_omega


def derive_unified_routes(candidate: dict[str, Any]) -> dict[str, Any]:
    exponents = candidate.get("exponents", {})
    sector_values = []
    for sector in candidate["sectors"]:
        inv = invariants(sector["theta"], sector["psi"])
        sector_values.append({"name": sector["name"], "relative_c_omega": relative_c_omega(inv, exponents), "invariants": inv})
    relative_values = [entry["relative_c_omega"] for entry in sector_values]
    common_relative = bool(relative_values) and max(relative_values) - min(relative_values) <= 1e-10
    c_star = candidate.get("c_star")
    q0 = None if c_star is None or not common_relative else float(c_star) * relative_values[0]

    quantum = candidate.get("quantum_data", {})
    if q0 is None:
        routes = {name: {"value": None, "status": "unknown_common_scale"} for name in ("symplectic", "phase", "oscillator", "detector")}
    else:
        phase_increment = float(quantum["phase_increment"])
        angular_frequency = float(quantum["angular_frequency"])
        detector_phase = float(quantum["detector_phase_increment"])
        routes = {
            "symplectic": {"value": q0, "status": "from_unified_action"},
            "phase": {"value": (q0 * phase_increment) / phase_increment, "status": "from_unified_action"},
            "oscillator": {"value": (q0 * angular_frequency) / angular_frequency, "status": "from_unified_action"},
            "detector": {"value": (q0 * detector_phase) / detector_phase, "status": "from_unified_action"},
        }
    known = [route["value"] for route in routes.values() if route["value"] is not None]
    common_routes = len(known) == 4 and max(known) - min(known) <= 1e-10
    return {
        "relative_sector_scales": sector_values,
        "common_relative_c_omega": common_relative,
        "c_star": c_star,
        "absolute_q0": q0,
        "routes": routes,
        "all_routes_agree": common_routes,
        "status": (
            "unified_q0_candidate_all_routes_agree"
            if common_routes
            else "absolute_scale_or_sector_universality_missing"
        ),
        "hbar_status": "not_identified",
        "limitations": [
            "c_star is an external dimensionful EFT parameter unless derived separately",
            "the route agreement follows from the shared effective action and is not four independent proofs",
            "the quantum transition and numerical identification with hbar remain open",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("единый_квантовый_кандидат.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_unified_quantum_routes_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: derive_unified_routes(candidate) for name, candidate in data["candidates"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
