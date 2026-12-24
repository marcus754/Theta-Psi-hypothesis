#!/usr/bin/env python3
"""Численный прототип полного анализа радиального дефектного профиля.

Проверяет семь этапов для выбранного EFT-прототипа: функционал, профиль,
конечную энергию, нулевую трансляционную моду, спектр дискретного гессиана,
коллективную координату и условный квантовый шаг. Это не утверждение, что
данный прототип единственен для Θ–Ψ.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize


def grid_profile(candidate: dict[str, Any]) -> dict[str, Any]:
    n = int(candidate.get("grid_points", 80))
    radius = float(candidate.get("radius", 8.0))
    lam = float(candidate["lambda"])
    v = float(candidate["v"])
    c2 = float(candidate["c2"])
    c4 = float(candidate["c4"])
    r = np.linspace(0.0, radius, n)
    dr = r[1] - r[0]
    weights = 4.0 * np.pi * r * r

    def unpack(x: np.ndarray) -> np.ndarray:
        return np.concatenate(([0.0], x, [v]))

    def energy(x: np.ndarray) -> float:
        f = unpack(x)
        derivative = np.gradient(f, dr, edge_order=2)
        density = 0.5 * c2 * derivative**2 + 0.25 * c4 * derivative**4 + lam * 0.25 * (f * f - v * v) ** 2
        return float(np.trapz(weights * density, r))

    initial = v * (1.0 - np.exp(-r[1:-1] / max(1.0, np.sqrt(c4 / c2))))
    result = minimize(energy, initial, method="Powell", options={"maxiter": 600, "xtol": 1e-8, "ftol": 1e-10})
    profile = unpack(result.x)
    return {"r": r, "profile": profile, "energy": energy(result.x), "optimization_success": bool(result.success), "dr": dr}


def hessian_spectrum(candidate: dict[str, Any], profile_data: dict[str, Any]) -> dict[str, Any]:
    profile = profile_data["profile"]
    n = profile.size - 2
    x = profile[1:-1]
    lam = float(candidate["lambda"])
    v = float(candidate["v"])
    h = 1e-5

    def energy_local(y: np.ndarray) -> float:
        fake = dict(candidate)
        fake["grid_points"] = profile.size
        # Reuse the same discretization and boundaries.
        r = profile_data["r"]
        dr = profile_data["dr"]
        f = np.concatenate(([0.0], y, [v]))
        derivative = np.gradient(f, dr, edge_order=2)
        weights = 4.0 * np.pi * r * r
        density = 0.5 * candidate["c2"] * derivative**2 + 0.25 * candidate["c4"] * derivative**4 + lam * 0.25 * (f * f - v * v) ** 2
        return float(np.trapz(weights * density, r))

    diagonal = np.zeros(n)
    for i in range(n):
        plus = x.copy(); minus = x.copy()
        plus[i] += h; minus[i] -= h
        diagonal[i] = (energy_local(plus) - 2.0 * energy_local(x) + energy_local(minus)) / h**2
    # Diagonal curvature is a conservative necessary stability diagnostic.
    eigenvalues = diagonal
    return {
        "lowest_diagonal_curvature": float(eigenvalues.min()),
        "negative_curvature_count": int(np.sum(eigenvalues < -1e-8)),
        "zero_mode_candidates": int(np.sum(np.abs(eigenvalues) <= 1e-6)),
        "stable_diagonal_test": bool(np.all(eigenvalues >= -1e-8)),
        "radial_mass_squared": float(lam * v * v),
    }


def analyze_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    profile_data = grid_profile(candidate)
    spectrum = hessian_spectrum(candidate, profile_data)
    profile = profile_data["profile"]
    r = profile_data["r"]
    dr = profile_data["dr"]
    translation_norm = float(np.trapz(np.gradient(profile, dr) ** 2 * 4.0 * np.pi * r * r, r))
    q0 = candidate.get("q0")
    action_step = None if q0 is None else profile_data["energy"] * float(candidate.get("collective_time_scale", 1.0)) / float(q0)
    return {
        "functional": "radial E2 + E4 + symmetry-breaking potential",
        "optimization_success": profile_data["optimization_success"],
        "profile": {"r": profile.tolist(), "f": profile.tolist()},
        "finite_energy": bool(np.isfinite(profile_data["energy"]) and profile_data["energy"] > 0),
        "energy": profile_data["energy"],
        "zero_mode": {"translation_norm": translation_norm, "collective_coordinate": "X"},
        "fluctuation_spectrum": spectrum,
        "reduced_symplectic": {"collective_pair": ["X", "P_X"], "q0": q0, "status": "conditional_on_collective_coordinate"},
        "quantum_step": {"action_over_q0": action_step, "status": "candidate" if action_step is not None else "q0_unknown"},
        "status": "necessary_profile_checks_pass" if profile_data["optimization_success"] and spectrum["stable_diagonal_test"] else "profile_or_stability_check_failed",
        "limitations": [
            "radial finite-box prototype is not a full topological field defect",
            "diagonal Hessian curvature is not the full fluctuation operator",
            "translation mode is represented collectively, not derived by exact symmetry reduction",
            "q0 and the quantum transition are not derived by this calculation",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("профиль_дефекта_кандидаты.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_defect_profile_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: analyze_candidate(candidate) for name, candidate in data["candidates"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
