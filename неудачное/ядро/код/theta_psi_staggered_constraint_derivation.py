#!/usr/bin/env python3
"""Аналитический вывод связей staggered-действия на одном ребре."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import sympy as sp


def derive_edge_constraints() -> dict[str, Any]:
    ae, N, beta = sp.symbols("a_e N beta", positive=True)
    ua, ur, us = sp.symbols("u_a u_R u_s")
    ga, gr, gs = sp.symbols("grad_a grad_R grad_s")
    Z = sp.symbols("Z", positive=True)
    p_a_e, p_R_e, p_s_e = sp.symbols("p_a_e p_R_e p_s_e")

    kinetic = -6 * ae * ua**2 / N + ae**3 * (ur**2 + Z * us**2) / (2 * N)
    p_edge = {
        "P_a_edge": sp.diff(kinetic, ua),
        "P_R_edge": sp.diff(kinetic, ur),
        "P_s_edge": sp.diff(kinetic, us),
    }
    shift_variation = sp.diff(kinetic.subs({ua: ua - beta * ga, ur: ur - beta * gr, us: us - beta * gs}), beta)
    shift_variation_in_momenta = sp.simplify(shift_variation.subs(beta, 0).subs({
        ua: -N * p_a_e / (12 * ae),
        ur: N * p_R_e / ae**3,
        us: N * p_s_e / (Z * ae**3),
    }))
    edge_constraint = p_a_e * ga + p_R_e * gr + p_s_e * gs
    edge_constraint_identity = sp.simplify(shift_variation_in_momenta + edge_constraint) == 0

    edge_hamiltonian = sp.simplify(sum(p_edge[name] * velocity for name, velocity in zip(p_edge, (ua, ur, us))) - kinetic)
    return {
        "edge_kinematic_momenta": {name: str(value) for name, value in p_edge.items()},
        "edge_shift_constraint": str(edge_constraint),
        "shift_variation": str(shift_variation),
        "shift_variation_identity": edge_constraint_identity,
        "edge_kinetic_hamiltonian": str(edge_hamiltonian),
        "node_momentum_assembly": "p_q[i] = dx/2 times (P_q_edge[i-1] + P_q_edge[i])",
        "node_lapse_constraint_assembly": "H[i] = 1/2 times (H_edge[i-1] + H_edge[i])",
        "primary_constraints": ["P_N[i] = 0", "P_beta[edge] = 0"],
        "status": "staggered_edge_constraints_analytically_derived",
        "limitations": [
            "формулы выведены для реберной кинетической части",
            "обратное решение реберных импульсов через узловые импульсы может быть сингулярным на checkerboard-модах",
            "замыкание собранных узловых связей ещё требует отдельного вывода",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "результаты" / "theta_psi_staggered_constraint_derivation_report.json")
    args = parser.parse_args()
    report = derive_edge_constraints()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
