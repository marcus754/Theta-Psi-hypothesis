#!/usr/bin/env python3
"""Неопределённости обратной реконструкции параметров Θ–Ψ.

Расширяет point-fit: наблюдения задаются парами value/sigma, fit взвешивается
в логарифмических переменных, а локальная ковариация оценивается по Якобиану.
Это диагностический Gaussian/Laplace-приближённый анализ, не полноценный
байесовский вывод.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from theta_psi_parameter_inference import PARAMETERS, predict


def infer_with_uncertainty(observations: dict[str, Any]) -> dict[str, Any]:
    names = [name for name in ("hbar", "vacuum_amplitude", "radial_mass", "defect_size", "defect_energy", "symplectic_scale") if observations.get(name) is not None]
    values = np.asarray([float(observations[name]["value"]) for name in names])
    sigmas = np.asarray([float(observations[name]["sigma"]) for name in names])
    if np.any(values <= 0) or np.any(sigmas <= 0):
        raise ValueError("значения и ошибки должны быть положительными")

    def residual(log_parameters: np.ndarray) -> np.ndarray:
        params = dict(zip(PARAMETERS, np.exp(log_parameters)))
        predicted = predict(params)
        return np.asarray([np.log(predicted[name] / values[i]) / (sigmas[i] / values[i]) for i, name in enumerate(names)])

    result = least_squares(residual, np.zeros(len(PARAMETERS)), max_nfev=3000, xtol=1e-12, ftol=1e-12, gtol=1e-12)
    fitted = dict(zip(PARAMETERS, np.exp(result.x)))
    rank = int(np.linalg.matrix_rank(result.jac, tol=1e-9))
    covariance = None
    standard_errors = None
    if rank == len(PARAMETERS) and len(names) >= len(PARAMETERS):
        fisher = result.jac.T @ result.jac
        covariance = np.linalg.inv(fisher).tolist()
        standard_errors = {
            name: float(fitted[name] * np.sqrt(max(0.0, covariance[i][i])))
            for i, name in enumerate(PARAMETERS)
        }
    return {
        "used_observations": names,
        "fitted_parameters": fitted,
        "weighted_chi_square": float(result.fun @ result.fun),
        "degrees_of_freedom": max(0, len(names) - len(PARAMETERS)),
        "jacobian_rank": rank,
        "parameter_count": len(PARAMETERS),
        "locally_identifiable": rank == len(PARAMETERS),
        "covariance_log_parameters": covariance,
        "one_sigma_parameter_errors": standard_errors,
        "status": "uncertainty_estimated" if standard_errors is not None else "uncertainty_underdetermined",
        "limitations": [
            "Gaussian local approximation in log-parameter space",
            "correlated and systematic experimental errors are not included unless supplied",
            "input observations in the example are synthetic",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("наблюдения_с_ошибками.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_parameter_uncertainty_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: infer_with_uncertainty(candidate) for name, candidate in data["candidates"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
