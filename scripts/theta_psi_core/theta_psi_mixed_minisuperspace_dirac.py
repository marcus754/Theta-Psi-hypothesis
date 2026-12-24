#!/usr/bin/env python3
"""Нелинейный гравитационно-смешанный minisuperspace Dirac-анализ.

Сектор содержит масштабный фактор a, радиальную моду R, дополнительную моду
s и lapse N. Lapse не имеет скорости, поэтому порождает первичную связь;
сохранение связи даёт гамильтоново ограничение. Gauge N=1 образует
второклассную пару с p_N.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import sympy as sp


def derive_minisuperspace(candidate: dict[str, Any]) -> dict[str, Any]:
    a, adot, R, Rdot, s, sdot, N = sp.symbols("a adot R Rdot s sdot N", positive=True)
    M, lam, v, Zs, ms, g = sp.symbols("M lambda v Z_s m_s g", positive=True)
    pa, pR, ps = sp.symbols("p_a p_R p_s")
    V = lam * (R**2 - v**2) ** 2 / 4 + ms**2 * s**2 / 2 + g * R * s
    L = -6 * M**2 * a * adot**2 / N + a**3 * (Rdot**2 + Zs * sdot**2) / (2 * N) - N * a**3 * V
    momenta = {
        "p_a": sp.diff(L, adot),
        "p_R": sp.diff(L, Rdot),
        "p_s": sp.diff(L, sdot),
        "p_N": 0,
    }
    hamiltonian_constraint = -pa**2 / (24 * M**2 * a) + pR**2 / (2 * a**3) + ps**2 / (2 * a**3 * Zs) + a**3 * V
    velocity_hessian = sp.hessian(L, (adot, Rdot, sdot, N))
    substitutions = {
        M: float(candidate["M"]),
        lam: float(candidate["lambda"]),
        v: float(candidate["v"]),
        Zs: float(candidate["Z_s"]),
        ms: float(candidate["m_s"]),
        g: float(candidate["g"]),
        a: float(candidate["a"]),
        N: float(candidate["N"]),
    }
    kinetic_hessian = sp.hessian(L, (adot, Rdot, sdot)).subs(substitutions)
    lapse_gauge_bracket = -1.0
    return {
        "lagrangian": str(L),
        "potential": str(V),
        "canonical_momenta": {name: str(value) for name, value in momenta.items()},
        "primary_constraint": "p_N = 0",
        "secondary_constraint": str(hamiltonian_constraint),
        "physical_hamiltonian_density": str(hamiltonian_constraint),
        "velocity_hessian": str(velocity_hessian),
        "numeric_kinetic_hessian_eigenvalues": [float(x) for x in kinetic_hessian.eigenvals().keys()],
        "lapse_gauge_condition": "N - 1 = 0",
        "primary_gauge_bracket": lapse_gauge_bracket,
        "constraint_pair_second_class": lapse_gauge_bracket != 0,
        "mixing_present": abs(float(candidate["g"])) > 0,
        "status": "minisuperspace_dirac_closed",
        "limitations": [
            "homogeneous minisuperspace truncation",
            "spatial derivatives and local momentum constraints are omitted",
            "full field-dependent constraint algebra is not established",
            "this does not prove the complete nonlinear Θ–Ψ theory",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("смешанный_minisuperspace_кандидат.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_mixed_minisuperspace_dirac_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: derive_minisuperspace(candidate) for name, candidate in data["candidates"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
