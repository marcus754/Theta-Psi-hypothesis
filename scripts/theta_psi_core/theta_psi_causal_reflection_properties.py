#!/usr/bin/env python3
"""Математические свойства причинного отражения Θ."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def corrected_reflection(theta: np.ndarray, covector: np.ndarray) -> np.ndarray:
    inverse = np.linalg.inv(theta)
    norm = float(covector @ inverse @ covector)
    return theta - 2.0 * np.outer(covector, covector) / norm


def analyze_matrix(theta: np.ndarray, covector: np.ndarray) -> dict[str, Any]:
    inverse = np.linalg.inv(theta)
    norm = float(covector @ inverse @ covector)
    corrected = corrected_reflection(theta, covector)
    raw = theta - 2.0 * np.outer(covector, covector)
    corrected_values = np.linalg.eigvalsh(corrected)
    raw_values = np.linalg.eigvalsh(raw)
    return {
        "theta_positive": bool(np.all(np.linalg.eigvalsh(theta) > 0)),
        "covector_inverse_theta_norm": norm,
        "corrected_metric_eigenvalues": corrected_values.tolist(),
        "corrected_signature": [int(np.sum(corrected_values < -1e-10)), int(np.sum(corrected_values > 1e-10))],
        "corrected_nondegenerate": abs(float(np.linalg.det(corrected))) > 1e-10,
        "raw_formula_eigenvalues": raw_values.tolist(),
        "raw_formula_signature": [int(np.sum(raw_values < -1e-10)), int(np.sum(raw_values > 1e-10))],
        "raw_formula_is_always_lorentzian": False,
        "corrected_formula": "g_munu = Theta_munu - 2 n_mu n_nu / (Theta^alpha beta n_alpha n_beta)",
        "meaning": "корректная формула отражает один Θ-нормированный ковектор и сохраняет положительность ортогонального подпространства",
    }


def analyze_reflection() -> dict[str, Any]:
    theta = np.diag([1.0, 2.0, 3.0, 4.0])
    n = np.array([1.0, 0.4, 0.2, 0.1])
    result = analyze_matrix(theta, n)
    counterexample_theta = np.diag([100.0, 1.0, 1.0, 1.0])
    counterexample_n = np.array([1.0, 0.0, 0.0, 0.0])
    counterexample = analyze_matrix(counterexample_theta, counterexample_n)
    return {
        "generic_test": result,
        "raw_formula_counterexample": counterexample,
        "six_meaning_checks": {
            "tensor_type": "u должен быть ковектором; если задан вектор, сначала нужен Θ или g для опускания индекса",
            "normalization": "n_mu Theta^mu nu n_nu = 1",
            "signature": "исправленная формула имеет одну отрицательную и три положительные собственные величины",
            "nondegeneracy": "следует из положительности Θ и ненулевой нормы n",
            "covariance": "формула тензорно ковариантна при совместном преобразовании Θ и n",
            "dynamics": "формула сама не выводит уравнения Θ и не выбирает n динамически",
        },
        "status": "causal_reflection_is_kinematically_meaningful_only_after_type_and_normalization_fix",
        "limitations": [
            "не доказано происхождение n из Θ–Ψ",
            "не выведено действие для Θ",
            "сигнатура проверена кинематически, не динамически",
            "это не вывод причинности всей теории",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_causal_reflection_properties.json")
    args = parser.parse_args()
    report = analyze_reflection()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
