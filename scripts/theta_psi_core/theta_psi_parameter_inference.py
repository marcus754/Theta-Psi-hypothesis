#!/usr/bin/env python3
"""Обратное восстановление параметров scale-generating сектора Θ–Ψ.

Неизвестные положительные параметры: c_star, v, lambda, c2, c4.
Наблюдаемые связи:

  hbar = c_star * 2 c4;
  m_R = sqrt(lambda) v;
  L = sqrt(c4/c2);
  E = 2 sqrt(c2 c4);
  symplectic_scale = c_star.

Вероятности детектора проверяются отдельно как нормированные данные и не
приписываются дефектному сектору без дополнительной динамической связи.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares


PARAMETERS = ("c_star", "v", "lambda", "c2", "c4")


def predict(parameters: dict[str, float]) -> dict[str, float]:
    c_star = parameters["c_star"]
    v = parameters["v"]
    lam = parameters["lambda"]
    c2 = parameters["c2"]
    c4 = parameters["c4"]
    return {
        "hbar": c_star * 2.0 * c4,
        "vacuum_amplitude": v,
        "radial_mass": np.sqrt(lam) * v,
        "defect_size": np.sqrt(c4 / c2),
        "defect_energy": 2.0 * np.sqrt(c2 * c4),
        "symplectic_scale": c_star,
    }


def infer_parameters(observations: dict[str, Any]) -> dict[str, Any]:
    names = [name for name in ("hbar", "vacuum_amplitude", "radial_mass", "defect_size", "defect_energy", "symplectic_scale") if observations.get(name) is not None]
    if not names:
        raise ValueError("нужно хотя бы одно положительное наблюдение")
    targets = np.asarray([float(observations[name]) for name in names])
    if np.any(targets <= 0):
        raise ValueError("наблюдаемые для логарифмического fit должны быть положительными")

    initial = np.log(np.ones(len(PARAMETERS)))

    def residual(log_parameters: np.ndarray) -> np.ndarray:
        params = dict(zip(PARAMETERS, np.exp(log_parameters)))
        values = predict(params)
        return np.asarray([np.log(values[name] / float(observations[name])) for name in names])

    result = least_squares(residual, initial, max_nfev=3000, xtol=1e-13, ftol=1e-13, gtol=1e-13)
    fitted = dict(zip(PARAMETERS, np.exp(result.x)))
    predicted = predict(fitted)
    jacobian_rank = int(np.linalg.matrix_rank(result.jac, tol=1e-9))
    detector = np.asarray(observations.get("detector_probabilities", []), dtype=float)
    detector_sum = float(detector.sum()) if detector.size else None
    detector_status = "unknown" if detector_sum is None else "normalized" if abs(detector_sum - 1.0) < 1e-10 and np.all(detector >= 0) else "invalid"
    return {
        "used_observations": names,
        "fitted_parameters": fitted,
        "predicted_observables": predicted,
        "maximum_log_residual": float(np.max(np.abs(result.fun))),
        "optimizer_success": bool(result.success),
        "jacobian_rank": jacobian_rank,
        "parameter_count": len(PARAMETERS),
        "locally_identifiable": jacobian_rank == len(PARAMETERS),
        "detector_probabilities": detector.tolist(),
        "detector_status": detector_status,
        "status": "locally_identifiable_fit" if jacobian_rank == len(PARAMETERS) else "underdetermined_fit",
        "limitations": [
            "hbar is used as an observed calibration input",
            "the model equations are the selected scale-generating EFT ansatz",
            "detector probabilities are not dynamically linked to defect parameters",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("обратные_наблюдения_параметров.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_parameter_inference_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: infer_parameters(candidate) for name, candidate in data["candidates"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
