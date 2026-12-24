#!/usr/bin/env python3
"""Проверка устойчивости scale-generating дефектного сектора.

Проверяются необходимые условия для модели E(L)=c2 L+c4/L и радиального
потенциала V=lambda/4(R^2-v^2)^2. Это не заменяет полного спектрального
анализа полевого дефекта.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def analyze_defect(candidate: dict[str, Any]) -> dict[str, Any]:
    lam = float(candidate["lambda"])
    v = float(candidate["v"])
    c2 = float(candidate["c2"])
    c4 = float(candidate["c4"])
    if min(lam, v, c2, c4) <= 0:
        return {"status": "rejected_signs", "stable": False}

    size = math.sqrt(c4 / c2)
    energy = 2.0 * math.sqrt(c2 * c4)
    curvature = 2.0 * c4 / size**3
    radial_mass_squared = lam * v**2
    fluctuation_wavenumbers = [float(k) for k in candidate.get("fluctuation_wavenumbers", [0.0, 1.0, 2.0])]
    fluctuation_eigenvalues = [k * k + radial_mass_squared for k in fluctuation_wavenumbers]
    local_stability = curvature > 0 and radial_mass_squared > 0 and all(value >= 0 for value in fluctuation_eigenvalues)

    q0 = candidate.get("q0")
    action_candidate = energy * size
    if q0 is None:
        quantum_status = "q0_unknown"
        quantum_step = None
    else:
        quantum_step = action_candidate / float(q0)
        quantum_status = "integer_step_candidate" if abs(quantum_step - round(quantum_step)) < 1e-10 else "noninteger_step"

    return {
        "status": "necessary_stability_conditions_pass" if local_stability else "stability_conditions_fail",
        "stable": local_stability,
        "defect_size": size,
        "defect_energy": energy,
        "energy_curvature_at_minimum": curvature,
        "radial_mass_squared": radial_mass_squared,
        "fluctuation_wavenumbers": fluctuation_wavenumbers,
        "fluctuation_eigenvalues": fluctuation_eigenvalues,
        "classical_action_candidate": action_candidate,
        "q0": q0,
        "action_over_q0": quantum_step,
        "quantum_status": quantum_status,
        "limitations": [
            "the field-theoretic defect profile is not solved",
            "translation, scale and gauge zero modes are not fully separated",
            "an integer action/q0 ratio does not derive the quantum transition",
            "q0=hbar is not assumed or identified",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("дефектные_кандидаты.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_defect_stability_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: analyze_defect(candidate) for name, candidate in data["candidates"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
