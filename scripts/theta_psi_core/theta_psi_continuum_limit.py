#!/usr/bin/env python3
"""Диагностика предела непрерывности решёточной алгебры Θ–Ψ."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from theta_psi_lattice_constraint_algebra import sample_algebra


def derivative_convergence(sizes: list[int]) -> dict[str, object]:
    errors = []
    for n in sizes:
        x = np.arange(n) * 2.0 * np.pi / n
        dx = 2.0 * np.pi / n
        numerical = (np.roll(np.sin(x), -1) - np.roll(np.sin(x), 1)) / (2.0 * dx)
        exact = np.cos(x)
        errors.append({"sites": n, "dx": dx, "max_error": float(np.max(np.abs(numerical - exact)))})
    log_dx = np.log([item["dx"] for item in errors])
    log_error = np.log([item["max_error"] for item in errors])
    slope = float(np.polyfit(log_dx, log_error, 1)[0])
    return {"samples": errors, "estimated_order": slope, "second_order_expected": slope > 1.5}


def constraint_convergence(sizes: list[int]) -> dict[str, object]:
    runs = [sample_algebra(n, samples=8, seed=100 + n) for n in sizes]
    residuals = [run["mean_closure_fit_residual"] for run in runs]
    return {
        "runs": runs,
        "residuals": residuals,
        "finite_and_small": bool(all(np.isfinite(residuals)) and max(residuals) < 1e-8),
        "continuum_closure_proved": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_continuum_limit_report.json")
    args = parser.parse_args()
    report = {
        "derivative_convergence": derivative_convergence([8, 16, 32, 64]),
        "constraint_convergence": constraint_convergence([4, 6, 8, 10]),
        "status": "discrete_convergence_diagnostic_only",
        "limitations": [
            "the continuum structure functions are not derived analytically",
            "finite lattice closure residual is not a proof of continuum first-class algebra",
            "boundary conditions and renormalization are omitted",
        ],
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
