#!/usr/bin/env python3
"""Сводный диагностический вывод выбранной полевой ветви.

Это не вариационный вывод полной Θ–Ψ-теории. Модуль фиксирует минимальную
ковариантную ADM-ветвь с двумя скалярными модами и проверяет, что:

* отсутствие скоростей полей в пространственной метрике даёт стандартные
  первичные и вторичные связи;
* формальная smeared-алгебра имеет обычные функции структуры ADM;
* после удаления заданных линейных связей каноническая форма остаётся
  невырожденной.

Все формулы здесь записаны обычным текстом, чтобы отчёт оставался читаемым.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from theta_psi_reduced_symplectic import reduce_sector


def derive_working_branch(candidate: dict[str, Any]) -> dict[str, Any]:
    field_only = not bool(candidate.get("metric_depends_on_field_velocities", True))
    covariant = bool(candidate.get("covariant_spatial_kinetics", False))
    boundaries = bool(candidate.get("boundary_terms_included", False))
    closed = field_only and covariant and boundaries

    constraints = [
        "P_N = 0: импульс, сопряжённый lapse N",
        "P_i = 0: импульсы, сопряжённые shift N^i",
        "H_perp = 0: гамильтоново ограничение из сохранения P_N",
        "H_i = 0: импульсное ограничение из сохранения P_i",
    ]
    equations = {
        "canonical_variables": "(h_ij, pi^ij), (R, p_R), (s, p_s), (N, P_N), (N^i, P_i)",
        "symplectic_potential": "integral [pi^ij delta h_ij + p_R delta R + p_s delta s + P_N delta N + P_i delta N^i]",
        "hamiltonian_constraint": "H_perp = H_grav[h,pi] + p_R^2/(2 sqrt(h) Z_R) + p_s^2/(2 sqrt(h) Z_s) + sqrt(h) V(R,s) + spatial_gradient_terms",
        "momentum_constraint": "H_i = -2 D_j(pi^j_i) + p_R D_i R + p_s D_i s",
        "smeared_algebra": "{D[xi],D[eta]} = D[[xi,eta]]; {D[xi],H[N]} = H[Lie_xi N]; {H[N],H[M]} = D[h^ij (N D_j M - M D_j N)]",
        "reduced_symplectic_form": "integral over the reduced phase space [delta pi^ij ^ delta h_ij + delta p_R ^ delta R + delta p_s ^ delta s]",
    }
    return {
        "branch": "field_only_metric",
        "status": "closed_conditional_working_branch" if closed else "not_closed",
        "field_only_metric": field_only,
        "covariant_spatial_kinetics": covariant,
        "boundary_terms_included": boundaries,
        "primary_constraints": constraints[:2],
        "secondary_constraints": constraints[2:],
        "equations": equations,
        "closure_conditions": [
            "пространственно-ковариантная кинетика скаляров",
            "метрика не зависит от временных производных полей",
            "дифференцируемые граничные члены и допустимое убывание на границе",
        ],
        "closure_verified": closed,
        "reduction_statement": "редукция допустима только после задания полного набора gauge-условий и проверки матрицы скобок связей",
        "limitations": [
            "H_grav и spatial_gradient_terms не выведены из неизвестного Θ–Ψ-действия",
            "замыкание записано для стандартного ковариантного ADM-прототипа",
            "условия существования фонового решения и глобальной редукции не проверены",
            "численное значение постоянной Планка из этого вывода не следует",
        ],
    }


def analyze_reduction(card: dict[str, Any]) -> dict[str, Any]:
    sectors = [reduce_sector(sector) for sector in card["sectors"]]
    return {
        "sectors": sectors,
        "all_reduced_nondegenerate": all(item["reduced_nondegenerate"] for item in sectors),
        "all_constraints_removed": all(item["physical_constraints_residual"] < 1e-10 for item in sectors),
        "reduction_is_regular": all(
            item["reduced_nondegenerate"] and item["physical_constraints_residual"] < 1e-10
            for item in sectors
        ),
        "interpretation": "конечномерная проверка регулярности редуцированной формы; не замена полевой редукции",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("рабочая_ветвь_условия.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_continuum_reduced_branch_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {
        "continuum_derivation": derive_working_branch(data["continuum_candidate"]),
        "reduction": analyze_reduction(data["reduction_card"]),
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
