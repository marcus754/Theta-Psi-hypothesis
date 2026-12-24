# -*- coding: utf-8 -*-
"""Однородное сокращение прежней конструкции действия Θ–Ψ.

Статус: историческая модель, не установленный лагранжиан гипотезы.
Формулы получаются из ``theory.unified_action``. Пространственный след
``sigma`` задаёт масштаб длины, который считывается дисперсией Ψ.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict

import sympy as sp

from theory.unified_action import homogeneous_reduction_ledger


@lru_cache(maxsize=1)
def unified_background_ledger() -> Dict[str, object]:
    """Вернуть сокращённый лагранжиан, заряды и уравнения движения."""
    source = homogeneous_reduction_ledger()
    u, sigma, R, phi = source["fields"]
    t = source["t"]
    s = source["s"]
    volume = source["volume"]
    y = source["y"]
    Cbar = source["Cbar"]
    Qdot = source["Qdot"]
    V_boundary = source["V_boundary"]
    lambda_c = source["lambda_c"]
    W = source["W"]

    Rdot = sp.diff(R, t)
    phidot = sp.diff(phi, t)
    kinetic = Qdot + (Rdot**2 + R**2 * phidot**2) / 2
    density_lagrangian = kinetic / s - V_boundary - lambda_c * y - s * W

    # Берём импульсы непосредственно из исходного лагранжиана: это сохраняет
    # единственный источник формул и исключает расхождение обозначений.
    momentum_u = source["momenta"][0]
    momentum_sigma = source["momenta"][1]

    return {
        **source,
        "density_lagrangian": density_lagrangian,
        "kinetic": kinetic,
        "momentum_u": momentum_u,
        "momentum_sigma": momentum_sigma,
        "phase_charge": source["phase_charge"],
        "eom_u": source["eom_u"],
        "eom_sigma": source["eom_sigma"],
        "eom_R": source["eom_R"],
        "eom_lambda_c": source["eom_lambda_c"],
        "central_branch": sp.Eq(sigma, u),
        "volume_time_product": sp.simplify(s * sp.exp(sigma)),
        "central_invariant": sp.simplify(
            (s * sp.exp(sigma)).subs(sigma, u)
        ),
        "cosmological_identification": sp.Eq(
            source["observed_scale"], sp.exp(sigma)
        ),
        "status": sp.Symbol("unified_background_reduction"),
    }


__all__ = ["unified_background_ledger"]
