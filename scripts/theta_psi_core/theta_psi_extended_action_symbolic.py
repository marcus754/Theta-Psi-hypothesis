#!/usr/bin/env python3
"""Символьный анализ расширенного квадратичного Θ–Ψ-сектора.

Расширение содержит радиальный потенциал, экспоненциальную связь массы
материи с R и отдельные кинетические коэффициенты tensor/scalar polarization.
Модуль выводит производные действия, bridge-коэффициенты и кинетический
гессиан. Полная нелинейная гравитационная теория в этот прототип не включена.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import sympy as sp


def derive_extended_action(candidate: dict[str, Any]) -> dict[str, Any]:
    R, v, lam, Mtheta, gmass = sp.symbols("R v lambda M_theta g_mass", positive=True)
    Zt, Zs, k = sp.symbols("Z_tensor Z_scalar k", real=True)
    m0 = sp.symbols("m0", positive=True)
    potential = lam * (R**2 - v**2) ** 2 / 4
    mass_function = m0 * sp.exp(gmass * (R - v) / Mtheta)
    beta5 = sp.simplify(Mtheta * sp.diff(sp.log(mass_function), R).subs(R, v))
    radial_force = sp.simplify(sp.diff(potential, R))
    radial_mass_sq = sp.simplify(sp.diff(potential, R, 2).subs(R, v))
    beta_pol = sp.simplify(Zs / Zt)
    kinetic_hessian = sp.diag(1, Zt, Zs)

    values = {
        "v": float(candidate["v"]),
        "lambda": float(candidate["lambda"]),
        "M_theta": float(candidate["M_theta"]),
        "g_mass": float(candidate["g_mass"]),
        "Z_tensor": float(candidate["Z_tensor"]),
        "Z_scalar": float(candidate["Z_scalar"]),
    }
    substitutions = {
        v: values["v"],
        lam: values["lambda"],
        Mtheta: values["M_theta"],
        gmass: values["g_mass"],
        Zt: values["Z_tensor"],
        Zs: values["Z_scalar"],
    }
    numeric = {
        "beta_5": float(beta5.subs(substitutions)),
        "beta_pol": float(beta_pol.subs(substitutions)),
        "radial_mass_squared": float(radial_mass_sq.subs(substitutions)),
        "radial_force_at_v": float(radial_force.subs(substitutions | {R: values["v"]})),
        "kinetic_eigenvalues": [float(x) for x in kinetic_hessian.subs(substitutions).eigenvals().keys()],
    }
    ghost_free = all(x > 0 for x in numeric["kinetic_eigenvalues"])
    return {
        "symbolic": {
            "potential": str(potential),
            "mass_function": str(mass_function),
            "beta_5": str(beta5),
            "beta_pol": str(beta_pol),
            "radial_force": str(radial_force),
            "radial_mass_squared": str(radial_mass_sq),
            "kinetic_hessian": str(kinetic_hessian),
        },
        "numeric": numeric,
        "ghost_free_kinetic_signs": ghost_free,
        "radial_vacuum_stationary": abs(numeric["radial_force_at_v"]) < 1e-12,
        "status": "extended_sector_symbolically_closed" if ghost_free and abs(numeric["radial_force_at_v"]) < 1e-12 else "extended_sector_failed_checks",
        "limitations": [
            "the extended sector is an EFT branch, not the unique fundamental action",
            "gravity/Theta derivative mixing and field-dependent constraints are omitted",
            "full nonlinear Dirac–Bergmann closure still requires the complete action",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("расширенное_действие_карточки.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_extended_action_symbolic_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: derive_extended_action(candidate) for name, candidate in data["actions"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
