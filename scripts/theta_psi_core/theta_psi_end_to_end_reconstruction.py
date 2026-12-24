#!/usr/bin/env python3
"""Сквозная реконструкция: операторы → связи → симплектика → q₀.

Это интегратор конечномерных диагностических модулей. Он не выбирает
фундаментальное действие и не объявляет общий масштаб постоянной Планка.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from theta_psi_operator_constraint_map import build_dynamical_card
from theta_psi_dirac_from_dynamics import derive_constraints
from theta_psi_reduced_symplectic import (
    canonical_form,
    compare_sector_normalizations,
    reduce_sector,
)
from theta_psi_first_order_symplectic import relative_canonical_scale, symplectic_from_one_form
from theta_psi_operator_to_one_form import one_form_from_operator_coefficients


def integrate_sector(sector: dict[str, Any]) -> dict[str, Any]:
    dynamical_card = build_dynamical_card(sector)
    dirac = derive_constraints(dynamical_card)
    constraints = dirac["all_constraints"] + dirac["diagnostic_gauge_conditions"]
    pairs = len(sector["velocity_coefficients"])
    if "symplectic_operator_coefficients" in sector:
        one_form = one_form_from_operator_coefficients(sector["symplectic_operator_coefficients"])
        omega = symplectic_from_one_form(one_form)
        derived_scale = relative_canonical_scale(omega)
        reduced_pairs = int(dirac["reduced_phase_dimension"] // 2)
        reference_form = canonical_form(reduced_pairs)
        one_form_source = "derived_from_operator_coefficients"
    elif "one_form_matrix" in sector:
        one_form = sector["one_form_matrix"]
        omega = symplectic_from_one_form(one_form)
        derived_scale = relative_canonical_scale(omega)
        reduced_pairs = int(dirac["reduced_phase_dimension"] // 2)
        reference_form = canonical_form(reduced_pairs)
        one_form_source = "supplied_one_form"
    else:
        omega = canonical_form(pairs, scale=float(sector.get("symplectic_scale", 1.0)))
        derived_scale = relative_canonical_scale(omega)
        reference_form = sector["reference_form"]
        one_form_source = "legacy_scale_input"
    reduction_card = {
        "name": sector["name"],
        "omega": omega.tolist(),
        "constraints": constraints,
        "reference_form": reference_form.tolist() if hasattr(reference_form, "tolist") else reference_form,
    }
    reduced = reduce_sector(reduction_card)
    normalization = compare_sector_normalizations(reduced, reference_form.tolist() if hasattr(reference_form, "tolist") else reference_form)
    return {
        "name": sector["name"],
        "operator_coefficients": sector,
        "dirac": dirac,
        "reduction": reduced,
        "normalization": normalization,
        "one_form_derived_scale": derived_scale,
        "one_form_source": one_form_source,
    }


def integrate_branch(branch: dict[str, Any]) -> dict[str, Any]:
    sectors = [integrate_sector(sector) for sector in branch["sectors"]]
    scales = [entry["normalization"]["relative_scale"] for entry in sectors]
    regular = all(entry["reduction"]["reduced_nondegenerate"] for entry in sectors)
    normalized = all(entry["normalization"]["same_normalization"] for entry in sectors)
    common = bool(scales) and all(value is not None for value in scales) and max(scales) - min(scales) < 1e-10
    q0_candidate = regular and normalized and common
    if q0_candidate:
        status = "common_q0_candidate_after_full_diagnostic_chain"
    elif not regular:
        status = "incomplete_reduction"
    elif not common:
        status = "different_sector_normalizations"
    else:
        status = "insufficient_data_for_common_q0"
    return {
        "name": branch["name"],
        "sectors": sectors,
        "common_relative_scale": float(np.mean(scales)) if common else None,
        "q0_candidate": q0_candidate,
        "status": status,
        "limitations": [
            "operator coefficients and symplectic scales are still finite-dimensional inputs",
            "diagnostic gauge rows are algorithmic, not derived gauge principles",
            "a common q0 candidate is not an identification with hbar",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("сквозные_ветви_q0.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_end_to_end_reconstruction_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {branch["name"]: integrate_branch(branch) for branch in data["branches"]}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
