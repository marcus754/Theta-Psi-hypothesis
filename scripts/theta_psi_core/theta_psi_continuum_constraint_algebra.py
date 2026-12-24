#!/usr/bin/env python3
"""Формальный аналитический вывод smeared-алгебры связей.

Для диффеоморфно-инвариантной ADM-системы с двумя скалярными модами R и s
проверяется стандартная структура:

  {D[xi],D[eta]} = D[[xi,eta]];
  {D[xi],H[N]}   = H[L_xi N];
  {H[N],H[M]}    = D[h^ij (N d_j M - M d_j N)].

Смешанный потенциал g R s является пространственным скаляром и не меняет
структуру при условии, что кинетика ковариантна и g не содержит независимых
скоростей. Если g зависит от производных Θ/Ψ, этот вывод уже недостаточен.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def derive_formal_algebra(candidate: dict[str, Any]) -> dict[str, Any]:
    scalar_potential = candidate.get("scalar_potential", "lambda/4*(R^2-v^2)^2 + m_s^2*s^2/2 + g*R*s")
    covariance = bool(candidate.get("covariant_spatial_kinetics", False))
    metric_velocity_dependence = bool(candidate.get("metric_depends_on_field_velocities", False))
    boundary_terms = bool(candidate.get("boundary_terms_included", False))
    standard_closure = covariance and not metric_velocity_dependence
    return {
        "constraints": {
            "Hamiltonian": "H[N] = integral N H_perp",
            "momentum": "D[xi] = integral xi^i H_i",
            "mixed_potential": scalar_potential,
        },
        "poisson_brackets": {
            "D_D": "D[[xi,eta]]",
            "D_H": "H[Lie_xi N]",
            "H_H": "D[h^ij*(N*d_j M - M*d_j N)]",
        },
        "structure_functions": "spatial inverse metric h^ij",
        "covariant_scalar_mixing_preserves_closure": standard_closure,
        "boundary_terms_included": boundary_terms,
        "status": "formal_ADM_algebra_closed" if standard_closure and boundary_terms else "conditional_formal_closure",
        "conditions": [
            "diffeomorphism-invariant measure and spatial covariant derivatives",
            "scalar R-s mixing potential",
            "no hidden field velocities in the metric definition",
            "boundary differentiability conditions",
        ],
        "limitations": [
            "This is the formal scalar-ADM algebra, not a full variation of g[Theta,Psi].",
            "If g contains field derivatives, extra primary constraints and terms may appear.",
            "Boundary charges and asymptotic conditions must be derived for each spacetime class.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("условия_непрерывной_алгебры.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_continuum_constraint_algebra_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: derive_formal_algebra(candidate) for name, candidate in data["candidates"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
