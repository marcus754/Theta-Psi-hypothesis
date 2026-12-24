# -*- coding: utf-8 -*-
"""Линейные связи смешанных компонент единого действия Θ–Ψ."""
from __future__ import annotations

from functools import lru_cache
from typing import Dict

import sympy as sp


@lru_cache(maxsize=1)
def linear_constraint_ledger() -> Dict[str, object]:
    """Вернуть кинетическую проекцию и импульсные связи при ненулевом k.

    Волновой вектор направлен вдоль третьей оси. Пять компонент бесследовой
    матрицы записаны в ортонормированном базисе. Порядок скоростей:
    (u, y, X1, X2, X3, X4, X5). X1 и X3 являются двумя поперечными
    тензорными поляризациями; X2 — продольная скалярная комбинация;
    X4 и X5 — векторные комбинации.
    """
    k = sp.symbols("k", nonzero=True, real=True)
    w_u, w_y, w_s = sp.symbols("w_u w_y w_s", positive=True, real=True)

    weights = sp.diag(w_u, w_y, w_s, w_s, w_s, w_s, w_s)
    root = sp.sqrt

    # v_cov = qdot - B b. Для k || e3:
    # U_y = ydot - k*b3/3,
    # U_X2 = X2dot + sqrt(2/3)*k*b3,
    # U_X4,5 = X4,5dot - k*b1,2/sqrt(2).
    shift_map = sp.zeros(7, 3)
    shift_map[1, 2] = k / 3
    shift_map[3, 2] = -root(sp.Rational(2, 3)) * k
    shift_map[5, 0] = k / root(2)
    shift_map[6, 1] = k / root(2)

    shift_operator = sp.simplify(shift_map.T * weights * shift_map)
    projector = sp.simplify(
        weights
        - weights
        * shift_map
        * shift_operator.inv()
        * shift_map.T
        * weights
    )

    p = sp.Matrix(sp.symbols("p_u p_y p_X1 p_X2 p_X3 p_X4 p_X5"))
    momentum_constraints = sp.simplify(shift_map.T * p)
    v_u, v_y, v_s = sp.symbols("v_u v_y v_s", positive=True, real=True)
    potential_hessian = sp.diag(v_u, v_y, v_s, v_s, v_s, v_s, v_s)
    breaking_operator = sp.simplify(
        shift_map.T * potential_hessian * shift_map
    )

    return {
        "k": k,
        "weights": weights,
        "shift_map": shift_map,
        "shift_operator": shift_operator,
        "reduced_kinetic": projector,
        "rank_before_shift": weights.rank(),
        "rank_after_shift": projector.rank(),
        "null_vectors": tuple(shift_map[:, i] for i in range(3)),
        "momenta": p,
        "momentum_constraints": momentum_constraints,
        "potential_hessian": potential_hessian,
        "breaking_operator": breaking_operator,
        "generic_second_class_constraints": 12,
        "central_constraint_chain": 4,
        "physical_theta_combinations_before_central": 4,
        "physical_theta_combinations": 3,
        "propagating_combinations": (
            sp.Symbol("u"),
            sp.Symbol("X_TT_plus"),
            sp.Symbol("X_TT_cross"),
        ),
        "status": sp.Symbol("linear_shift_constraints_closed"),
    }


__all__ = ["linear_constraint_ledger"]
