#!/usr/bin/env python3
"""Скоростная зависимость метрики и граничные условия."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import sympy as sp


def analyze_velocity_metric(candidate: dict[str, Any]) -> dict[str, Any]:
    a, ad, R, Rd, s, sd, N = sp.symbols("a adot R Rdot s sdot N", positive=True)
    M, Z, alpha = sp.symbols("M Z alpha", real=True)
    metric_factor = 1 + alpha * Rd**2
    L = -6 * M**2 * a * ad**2 * metric_factor / N + a**3 * (Rd**2 + Z * sd**2) / (2 * N)
    hessian = sp.hessian(L, (ad, Rd, sd))
    values = {a: float(candidate["a"]), N: float(candidate["N"]), M: float(candidate["M"]), Z: float(candidate["Z"]), alpha: float(candidate["alpha"]), ad: float(candidate["ad"]), Rd: float(candidate["Rd"]), sd: float(candidate["sd"])}
    numeric = hessian.subs(values)
    determinant = float(numeric.det())
    boundary_ok = bool(candidate.get("boundary_term_present", False) and candidate.get("falloff_conditions", False))
    return {
        "metric_factor": str(metric_factor),
        "velocity_hessian": str(hessian),
        "numeric_hessian_determinant": determinant,
        "regular_velocity_legendre_map": abs(determinant) > 1e-10,
        "higher_derivative_risk": abs(float(candidate["alpha"])) > 0,
        "extra_constraint_analysis_required": abs(float(candidate["alpha"])) > 0,
        "boundary_differentiability": boundary_ok,
        "status": "requires_higher_derivative_and_boundary_analysis" if abs(float(candidate["alpha"])) > 0 or not boundary_ok else "finite_velocity_conditions_satisfied",
        "limitations": [
            "minisuperspace Hessian is not the full covariant Hessian",
            "nonzero alpha can make curvature contain higher time derivatives",
            "boundary result checks declared conditions, not a complete variation",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("velocity_metric_boundary_candidates.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_velocity_metric_boundaries.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: analyze_velocity_metric(candidate) for name, candidate in data["candidates"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
