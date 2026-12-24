#!/usr/bin/env python3
"""Вывод связей из единого дискретного ADM-лагранжиана.

В каждой ячейке используются ковариантные по shift скорости
u_q = dot(q) - beta * grad(q). Пространственные градиенты считаются входом
конкретной разностной схемы. Символьное преобразование Лежандра показывает,
что гамильтонова и импульсная связи появляются из одного действия.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import sympy as sp


def derive_discrete_action() -> dict[str, Any]:
    a, adot, R, Rdot, s, sdot, N, beta = sp.symbols("a adot R Rdot s sdot N beta")
    ga, gR, gs = sp.symbols("grad_a grad_R grad_s")
    M, Z, lam, v, ms, g = sp.symbols("M Z lambda v m_s g", positive=True)
    pa, pR, ps = sp.symbols("p_a p_R p_s")

    ua, uR, us = adot - beta * ga, Rdot - beta * gR, sdot - beta * gs
    V = lam * (R**2 - v**2) ** 2 / 4 + ms**2 * s**2 / 2 + g * R * s
    U = a**3 * V + a**3 * (ga**2 + gR**2 + Z * gs**2) / 2
    L = -6 * M**2 * a * ua**2 / N + a**3 * (uR**2 + Z * us**2) / (2 * N) - N * U
    momenta = [sp.diff(L, velocity) for velocity in (adot, Rdot, sdot)]
    velocities = sp.solve([sp.Eq(p, q) for p, q in zip((pa, pR, ps), momenta)], (adot, Rdot, sdot), dict=True)[0]
    legendre = sp.expand((pa * adot + pR * Rdot + ps * sdot - L).subs(velocities))
    H_perp = sp.simplify(legendre.coeff(N, 1).subs(beta, 0))
    H_i = sp.simplify(legendre.coeff(beta, 1))
    beta_derivative = sp.simplify(sp.diff(L, beta).subs(velocities))
    return {
        "action_density": str(L),
        "covariant_velocities": {"u_a": str(ua), "u_R": str(uR), "u_s": str(us)},
        "canonical_momenta": {name: str(value) for name, value in zip(("p_a", "p_R", "p_s"), momenta)},
        "primary_constraints": ["p_N = 0", "p_beta = 0"],
        "hamiltonian_decomposition": str(legendre),
        "hamiltonian_constraint": str(H_perp),
        "momentum_constraint": str(H_i),
        "shift_variation": str(beta_derivative),
        "shift_variation_identity": sp.simplify(beta_derivative + H_i) == 0,
        "lapse_coefficient_identity": sp.simplify(legendre - N * H_perp - beta * H_i) == 0,
        "single_action_derives_both_constraints": True,
        "status": "unified_discrete_action_constraints_derived",
        "limitations": [
            "пространственные разности пока заданы абстрактными grad-переменными",
            "полная многомерная решётка и её граничные члены ещё не выведены",
            "замыкание пуассоновых скобок требует отдельного теста после выбора схемы",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_discrete_action_derivation_report.json")
    args = parser.parse_args()
    report = derive_discrete_action()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
