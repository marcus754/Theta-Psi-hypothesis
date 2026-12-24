#!/usr/bin/env python3
"""Сопоставление карточек Θ–Ψ с первым наблюдательным контрактом.

Модуль использует только наблюдаемые, для которых в карточке есть явная
связь с диагностикой ветви. Неизвестный параметр не считается ни прошедшим,
ни нарушившим ограничение.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


CONTRACT: dict[str, dict[str, Any]] = {
    "gw_speed_difference": {
        "label": "(v_GW − c) / c",
        "interval": [-3.0e-15, 7.0e-16],
        "source": "https://arxiv.org/abs/1710.05834",
        "source_note": "GW170817 и GRB 170817A; опубликованный интервал для разности скоростей.",
    },
    "ppn_gamma_minus_one": {
        "label": "γ − 1",
        "interval": [-2.0e-6, 4.4e-5],
        "source": "https://doi.org/10.1038/35093000",
        "source_note": "Cassini: γ − 1 = (2.1 ± 2.3) × 10⁻⁵; интервал построен как центральное значение ± 1σ.",
    },
    "extra_polarizations": {
        "label": "дополнительные поляризации",
        "interval": [0.0, 0.0],
        "source": "https://dcc.ligo.org/LIGO-P1700369/public",
        "source_note": "Стандартный GR-предел имеет две тензорные поляризации; численные пределы зависят от анализа и модели.",
    },
    "fifth_force_strength": {
        "label": "сила дополнительного дальнодействующего взаимодействия",
        "interval": [0.0, 0.0],
        "source": None,
        "source_note": "Универсального числа нет: предел зависит от дальности, состава источника и механизма экранирования.",
    },
}


def _status(value: float | None, interval: list[float | None]) -> str:
    if value is None:
        return "unknown"
    lower, upper = interval
    if lower is not None and value < lower:
        return "fails"
    if upper is not None and value > upper:
        return "fails"
    return "passes"


def _derived_speed_difference(branch: dict[str, Any]) -> float | None:
    symbols = branch.get("principal_symbol", {}).get("symbols", [])
    if not symbols:
        return None
    speed_squared = symbols[0].get("speed_squared")
    if speed_squared is None or speed_squared < 0:
        return None
    return math.sqrt(speed_squared) - 1.0


def evaluate_branch(branch: dict[str, Any]) -> dict[str, Any]:
    specification = branch["specification"]
    declared = specification.get("observables") or {}
    results: dict[str, dict[str, Any]] = {}

    gw_delta = _derived_speed_difference(branch)
    results["gw_speed_difference"] = {
        "value": gw_delta,
        "status": _status(gw_delta, CONTRACT["gw_speed_difference"]["interval"]),
        "derivation": "первая скорость из главного символа ветви: sqrt(c_space² / -c_time²) − 1",
    }

    for key in ("ppn_gamma_minus_one", "extra_polarizations", "fifth_force_strength"):
        value = declared.get(key)
        results[key] = {
            "value": value,
            "status": _status(value, CONTRACT[key]["interval"]),
            "derivation": "значение должно быть выведено из слабополевого или волнового решения ветви",
        }

    statuses = [item["status"] for item in results.values()]
    if "fails" in statuses:
        overall = "excluded"
    elif all(status == "passes" for status in statuses):
        overall = "passes_current_contract"
    else:
        overall = "underdetermined"
    return {
        "name": specification["name"],
        "observables": results,
        "overall_status": overall,
    }


def generate_report(branch_report: dict[str, Any]) -> dict[str, Any]:
    branches = [evaluate_branch(branch) for branch in branch_report["branches"]]
    return {
        "status": "first observational screening; not a global exclusion theorem",
        "contract": CONTRACT,
        "branches": branches,
        "limitations": [
            "The GW170817 bound constrains the propagation speed in the event interpretation used by the source paper.",
            "The Cassini value is a weak-field PPN constraint, not a strong-field test.",
            "Unknown observables are not treated as passes.",
            "A full branch must derive observables from its field equations rather than declare them by hand.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--branches",
        type=Path,
        default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "рабочие_ветви_отчёт.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_observables_report.json",
    )
    args = parser.parse_args()
    report = generate_report(json.loads(args.branches.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
