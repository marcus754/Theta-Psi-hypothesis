#!/usr/bin/env python3
"""Связка EFT-коэффициентов с выводом ограничений.

Коэффициенты задают локальный квадратичный гессиан по скоростям и квадратичный
гамильтониан. Далее используется общий Dirac–Bergmann-модуль. Это первый
автоматический мост «операторный базис → связи», но ещё не полный полевой
вывод Θ–Ψ.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from theta_psi_dirac_from_dynamics import derive_constraints


def build_dynamical_card(data: dict[str, Any]) -> dict[str, Any]:
    velocity = np.asarray(data["velocity_coefficients"], dtype=float)
    hamiltonian = np.asarray(data["hamiltonian_diagonal"], dtype=float)
    n = velocity.size
    if hamiltonian.size != 2 * n:
        raise ValueError("hamiltonian_diagonal должен иметь длину 2N")
    return {
        "velocity_hessian": np.diag(velocity).tolist(),
        "hamiltonian_hessian": np.diag(hamiltonian).tolist(),
    }


def analyze_operator_branch(branch: dict[str, Any]) -> dict[str, Any]:
    card = build_dynamical_card(branch)
    result = derive_constraints(card)
    return {
        "name": branch["name"],
        "operator_coefficients": branch,
        "derived_dynamics": card,
        "dirac_analysis": result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("операторные_ветви_связей.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_operator_constraint_map_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {branch["name"]: analyze_operator_branch(branch) for branch in data["branches"]}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
