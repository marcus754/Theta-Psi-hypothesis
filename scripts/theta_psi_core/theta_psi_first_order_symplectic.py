#!/usr/bin/env python3
"""Вывод постоянной симплектической формы из кинематической one-form.

Если кинематическая one-form имеет вид a_A(z) dz^A, а a_A(z) = M_AB z^B,
то симплектическая матрица равна Omega_AB = M_BA - M_AB. Масштаб извлекается
из самой формы и не задаётся отдельным полем symplectic_scale.
"""
from __future__ import annotations

import numpy as np


def one_form_matrix(values: list[list[float]]) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("матрица one-form должна быть квадратной")
    return matrix


def symplectic_from_one_form(values: list[list[float]]) -> np.ndarray:
    matrix = one_form_matrix(values)
    return matrix.T - matrix


def relative_canonical_scale(omega: np.ndarray, tolerance: float = 1e-10) -> dict[str, float | bool | None]:
    if omega.shape[0] != omega.shape[1] or not np.allclose(omega + omega.T, 0.0, atol=tolerance):
        raise ValueError("Omega должна быть квадратной кососимметричной матрицей")
    pairs = omega.shape[0] // 2
    even_dimension = omega.shape[0] % 2 == 0
    reference = np.zeros_like(omega)
    for i in range(pairs):
        reference[2 * i, 2 * i + 1] = 1.0
        reference[2 * i + 1, 2 * i] = -1.0
    denominator = float(np.sum(reference * reference))
    raw = float(np.sum(omega * reference) / denominator)
    residual = min(float(np.linalg.norm(omega - raw * reference)), float(np.linalg.norm(omega + raw * reference)))
    rank = int(np.linalg.matrix_rank(omega, tol=tolerance))
    return {
        "relative_scale": abs(raw),
        "orientation_sign": 1 if raw >= 0 else -1,
        "canonical_shape": even_dimension and residual <= tolerance,
        "shape_residual": residual,
        "rank": rank,
        "nondegenerate": rank == omega.shape[0] and omega.shape[0] % 2 == 0,
    }
