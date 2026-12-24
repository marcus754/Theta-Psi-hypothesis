#!/usr/bin/env python3
"""Построение кинематической one-form из коэффициентов EFT-оператора.

Для каждой канонической пары используется первый порядок операторного члена
с коэффициентом c_Omega. Матрица one-form выбирается так, чтобы после
дифференцирования получалась каноническая симплектика с масштабом c_Omega.
Это параметризация эффективного оператора, а не фундаментальный постулат.
"""
from __future__ import annotations

import numpy as np


def one_form_from_operator_coefficients(coefficients: list[float]) -> list[list[float]]:
    if not coefficients or any(float(value) == 0.0 for value in coefficients):
        raise ValueError("коэффициент c_Omega каждой канонической пары должен быть ненулевым")
    pairs = len(coefficients)
    matrix = np.zeros((2 * pairs, 2 * pairs), dtype=float)
    for i, value in enumerate(coefficients):
        scale = float(value)
        matrix[2 * i, 2 * i + 1] = -scale / 2.0
        matrix[2 * i + 1, 2 * i] = scale / 2.0
    return matrix.tolist()


def symplectic_scale_from_operator(coefficients: list[float]) -> list[float]:
    return [abs(float(value)) for value in coefficients]
