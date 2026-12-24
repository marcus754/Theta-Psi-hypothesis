#!/usr/bin/env python3
"""Дискретный ADM-прототип с lapse, shift и локальными связями.

На одном пространственном узле с заданными конечными разностями градиентов
строится ADM-подобный локальный лагранжиан. Lapse N и shift beta не имеют
скоростей: их первичные связи дают локальные Hamiltonian- и momentum-условия.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import sympy as sp


def derive_local_adm(candidate: dict[str, Any]) -> dict[str, Any]:
    a, ad, R, Rd, s, sd, N, beta = sp.symbols("a adot R Rdot s sdot N beta", positive=True)
    ga, gR, gs = sp.symbols("grad_a grad_R grad_s", real=True)
    M, Z, lam, v, ms, g = sp.symbols("M Z lambda v m_s g", positive=True)
    pa, pR, ps = sp.symbols("p_a p_R p_s")

    ua = ad - beta * ga
    uR = Rd - beta * gR
    us = sd - beta * gs
    potential = lam * (R**2 - v**2) ** 2 / 4 + ms**2 * s**2 / 2 + g * R * s
    spatial = a**3 * (ga**2 + gR**2 + Z * gs**2) / 2
    L = -6 * M**2 * a * ua**2 / N + a**3 * (uR**2 + Z * us**2) / (2 * N) - N * (a**3 * potential + spatial)

    hamiltonian_constraint = -pa**2 / (24 * M**2 * a) + pR**2 / (2 * a**3) + ps**2 / (2 * a**3 * Z) + a**3 * potential + spatial
    momentum_constraint = pa * ga + pR * gR + ps * gs
    velocity_hessian = sp.hessian(L, (ad, Rd, sd))
    values = {
        M: float(candidate["M"]), Z: float(candidate["Z"]), lam: float(candidate["lambda"]), v: float(candidate["v"]),
        ms: float(candidate["m_s"]), g: float(candidate["g"]), a: float(candidate["a"]), N: float(candidate["N"]),
        ga: float(candidate["grad_a"]), gR: float(candidate["grad_R"]), gs: float(candidate["grad_s"]), beta: float(candidate["beta"]),
    }
    numeric_hessian = velocity_hessian.subs(values)
    return {
        "lagrangian": str(L),
        "primary_constraints": ["p_N = 0", "p_beta = 0"],
        "secondary_hamiltonian_constraint": str(hamiltonian_constraint),
        "secondary_momentum_constraint": str(momentum_constraint),
        "potential_with_mixing": str(potential),
        "spatial_gradient_energy": str(spatial),
        "velocity_hessian": str(velocity_hessian),
        "numeric_velocity_hessian_rank": int(numeric_hessian.rank()),
        "numeric_velocity_hessian_shape": list(numeric_hessian.shape),
        "gauge_conditions": ["N - 1 = 0", "beta = 0"],
        "local_constraints_present": True,
        "status": "local_discrete_adm_constraints_derived",
        "limitations": [
            "one local finite-difference cell, not the continuum constraint algebra",
            "boundary terms and constraint propagation across the lattice are omitted",
            "full nonlinear field-dependent Poisson brackets remain to be proved",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("дискретный_ADM_кандидат.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_discrete_adm_dirac_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: derive_local_adm(candidate) for name, candidate in data["candidates"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
