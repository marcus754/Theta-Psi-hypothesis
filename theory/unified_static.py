# -*- coding: utf-8 -*-
"""Стационарная сферическая ветвь единого действия Θ–Ψ."""
from __future__ import annotations

from functools import lru_cache
from typing import Dict

import sympy as sp


@lru_cache(maxsize=1)
def spherical_static_ledger() -> Dict[str, sp.Expr]:
    """Вернуть радиальный оператор, линейное решение и локальный баланс."""
    r = sp.symbols("r", positive=True, real=True)
    u = sp.Function("u")(r)
    rho = sp.Function("rho_E")(r)
    A, zeta, Lambda, mass, c = sp.symbols(
        "A zeta Lambda M c", positive=True, real=True
    )

    laplace_u = sp.diff(u, r, 2) + 2 * sp.diff(u, r) / r
    bilaplace_u = sp.diff(laplace_u, r, 2) + 2 * sp.diff(laplace_u, r) / r
    V_boundary = Lambda**4 * (2 * (sp.cosh(u) - 1) - u**2)
    equation = (
        zeta * c**2 * bilaplace_u
        - A * c**2 * laplace_u
        + sp.diff(V_boundary, u)
        - sp.exp(-u) * rho
    )

    ell = sp.sqrt(zeta / A)
    point_profile = mass / (4 * sp.pi * A * r) * (1 - sp.exp(-r / ell))
    center_value = sp.limit(point_profile, r, 0, dir="+")
    far_coefficient = sp.limit(r * point_profile, r, sp.oo)

    u_cell, density = sp.symbols("u_cell rho_cell", nonnegative=True, real=True)
    cell_energy = Lambda**4 * (
        2 * (sp.cosh(u_cell) - 1) - u_cell**2
    ) + sp.exp(-u_cell) * density
    cell_equation = sp.diff(cell_energy, u_cell)

    return {
        "r": r,
        "u": u,
        "rho": rho,
        "A": A,
        "zeta": zeta,
        "Lambda": Lambda,
        "mass": mass,
        "c": c,
        "laplace_u": laplace_u,
        "bilaplace_u": bilaplace_u,
        "V_boundary": V_boundary,
        "equation": equation,
        "ell": ell,
        "point_profile": point_profile,
        "center_value": center_value,
        "far_coefficient": far_coefficient,
        "cell_energy": cell_energy,
        "cell_equation": cell_equation,
        "status": sp.Symbol("unified_spherical_static_branch"),
    }


__all__ = ["spherical_static_ledger"]
