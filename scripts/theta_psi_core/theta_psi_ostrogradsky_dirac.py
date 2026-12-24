#!/usr/bin/env python3
"""Ostrogradsky/Dirac-диагностика velocity-dependent ветви.

Используется локальный ускорительный прототип
L_HD = K/2 * (Rddot + alpha*Rdot^2)^2 + c/2*Rdot^2 - V(R).
Гессиан по ускорению определяет, является ли ветвь вырожденной. Невырожденная
ветвь имеет дополнительный Ostrogradsky-канал; вырожденная получает первичную
связь P_R=0 и требует дальнейшего анализа сохранения.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import sympy as sp


def derive_ostrogradsky(candidate: dict[str, Any]) -> dict[str, Any]:
    R, Rd, Rdd, alpha, K, c, lam, v = sp.symbols("R Rdot Rddot alpha K c lambda v")
    V = lam * (R**2 - v**2) ** 2 / 4
    L = K * (Rdd + alpha * Rd**2) ** 2 / 2 + c * Rd**2 / 2 - V
    P_R = sp.diff(L, Rdd)
    hessian = sp.hessian(L, (Rdd,))
    values = {
        alpha: float(candidate["alpha"]), K: float(candidate["K"]), c: float(candidate["c"]),
        lam: float(candidate["lambda"]), v: float(candidate["v"]),
    }
    numeric_hessian = float(hessian.subs(values)[0, 0])
    nondegenerate = abs(numeric_hessian) > 1e-12
    if nondegenerate:
        primary_constraints = []
        reduced_status = "not_reduced_ostrogradsky_pair_present"
        ghost_status = "ghost_risk_non_degenerate_acceleration_hessian"
    else:
        primary_constraints = ["P_R = 0"]
        reduced_status = "degenerate_branch_requires_secondary_analysis"
        ghost_status = "no_ostrogradsky_pair_at_this_order"
    return {
        "lagrangian": str(L),
        "higher_derivative_momentum_P_R": str(P_R),
        "acceleration_hessian": str(hessian),
        "numeric_acceleration_hessian": numeric_hessian,
        "hessian_rank": 1 if nondegenerate else 0,
        "primary_constraints": primary_constraints,
        "ghost_status": ghost_status,
        "reduced_symplectic_status": reduced_status,
        "boundary_term_required": True,
        "status": "reject_or_extend_degenerate_completion" if nondegenerate else "degenerate_candidate_for_secondary_analysis",
        "limitations": [
            "single local higher-derivative prototype",
            "full covariant curvature and all fields are not expanded",
            "degenerate branch still needs complete secondary and tertiary consistency",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("ostrogradsky_ветви.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_ostrogradsky_dirac_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: derive_ostrogradsky(candidate) for name, candidate in data["branches"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
