#!/usr/bin/env python3
"""Размерностные условия для c_* и квантового перехода.

Размерности задаются тройками степеней M, L, T. Модуль проверяет, может ли
карточка построить размер действия, сохраняется ли он после редукции и
замыкается ли заявленная цепочка симплектика → фаза → вероятности.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


ACTION_DIMENSION = (1, 2, -1)


def add_dimensions(left: tuple[int, int, int], right: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple(a + b for a, b in zip(left, right))


def scale_dimensions(scales: dict[str, list[int]]) -> dict[str, tuple[int, int, int]]:
    return {name: tuple(int(x) for x in value) for name, value in scales.items()}


def analyze_dimensions(candidate: dict[str, Any]) -> dict[str, Any]:
    scales = scale_dimensions(candidate.get("dimensionful_scales", {}))
    action_combinations = candidate.get("action_scale_combinations", [])
    combinations = []
    for combination in action_combinations:
        dimension = (0, 0, 0)
        valid = True
        for name, power in combination.items():
            if name not in scales:
                valid = False
                break
            dimension = tuple(dimension[i] + scales[name][i] * int(power) for i in range(3))
        combinations.append({"combination": combination, "dimension": dimension, "matches_action": valid and dimension == ACTION_DIMENSION})
    has_action_scale = any(item["matches_action"] for item in combinations)
    fixing_relation = candidate.get("dimensionless_fixing_relation")
    reduction_invariant = candidate.get("reduction_preserves_scale") is True
    return {
        "field_dimensions": candidate.get("field_dimensions", {}),
        "action_dimension_MLT": ACTION_DIMENSION,
        "available_scales": scales,
        "tested_combinations": combinations,
        "dimensionful_action_scale_exists": has_action_scale,
        "dimensionless_fixing_relation": fixing_relation,
        "reduction_preserves_scale": reduction_invariant,
        "status": (
            "dimensionful_scale_candidate"
            if has_action_scale and fixing_relation and reduction_invariant
            else "no_dimensionful_scale_closed"
        ),
    }


def analyze_quantum_transition(candidate: dict[str, Any]) -> dict[str, Any]:
    q0 = candidate.get("q0")
    action_increments = candidate.get("action_increments", [])
    phases = None if q0 in (None, 0) else [float(action) / float(q0) for action in action_increments]
    amplitudes = np.asarray(candidate.get("amplitudes", []), dtype=float)
    norm = float(amplitudes @ amplitudes) if amplitudes.size else 0.0
    probabilities = None if norm <= 0 else [float(x * x / norm) for x in amplitudes]
    phase_derived = candidate.get("phase_rule_status") == "derived"
    probability_derived = candidate.get("event_rule_status") == "derived"
    return {
        "q0": q0,
        "phases": phases,
        "probabilities": probabilities,
        "phase_rule_status": "closed" if phase_derived and phases is not None else "open",
        "probability_rule_status": "closed" if probability_derived and probabilities is not None else "open",
        "transition_status": "closed" if phase_derived and probability_derived and phases is not None else "open",
    }


def analyze_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    dimensions = analyze_dimensions(candidate)
    quantum = analyze_quantum_transition(candidate)
    q0_source = candidate.get("q0_source_status") == "derived"
    observed_identification = candidate.get("observed_hbar_identification") == "derived"
    closure = (
        dimensions["status"] == "dimensionful_scale_candidate"
        and quantum["transition_status"] == "closed"
        and q0_source
    )
    if closure and observed_identification:
        hbar_status = "hbar_candidate_identified"
    elif closure:
        hbar_status = "q0_chain_closed_but_hbar_not_identified"
    else:
        hbar_status = "hbar_chain_open"
    return {
        "dimensions": dimensions,
        "quantum_transition": quantum,
        "q0_source_status": candidate.get("q0_source_status", "unknown"),
        "observed_hbar_identification": candidate.get("observed_hbar_identification", "unknown"),
        "hbar_status": hbar_status,
        "limitations": [
            "dimensional matching alone does not select a numerical coefficient",
            "probability normalization is a diagnostic unless derived from event dynamics",
            "no numerical value of observed hbar is inserted by this module",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("кандидаты_размерность_квантование.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_dimension_quantum_conditions.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: analyze_candidate(candidate) for name, candidate in data["candidates"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
