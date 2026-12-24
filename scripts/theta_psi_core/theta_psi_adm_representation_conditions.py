#!/usr/bin/env python3
"""Условия представления исходных Θ–Ψ в непрерывных переменных ADM."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def analyze_mapping() -> dict[str, Any]:
    return {
        "psi_mapping": {
            "source": "Psi = R exp(i phi)",
            "candidate_adm_fields": ["R", "phi"],
            "status": "conditional_scalar_sector_mapping",
            "reason": "комплексное поле можно локально представить двумя вещественными компонентами",
        },
        "theta_mapping": {
            "source": "Theta_munu — положительный симметричный тензор",
            "candidate_adm_field": "g_munu = F_munu(Theta, Psi)",
            "status": "not_derived",
            "missing": [
                "явное отображение Θ в лоренцеву метрику",
                "доказательство сигнатуры и невырожденности",
                "доказательство отсутствия временных производных в F",
                "вариационный вывод уравнений для Θ_munu",
            ],
        },
        "reduced_mapping": {
            "theta_eff": "sqrt(Theta_munu u^mu u^nu)",
            "status": "reduced_only",
            "meaning": "theta_eff может быть скаляром редуцированного контура, но не заменяет полный тензор Θ_munu",
        },
        "adm_completion": {
            "status": "conditional_completion_only",
            "valid_if": [
                "выведено g_munu = F_munu(Theta, Psi)",
                "получено ковариантное действие с G_AB без скоростей",
                "доказана невырожденность и подходящая сигнатура",
            ],
        },
        "conclusion": "непрерывный ADM-вывод завершён для условного completion-класса, но ещё не выведен из исходных Θ_munu и Psi",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_adm_representation_conditions.json")
    args = parser.parse_args()
    report = analyze_mapping()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
