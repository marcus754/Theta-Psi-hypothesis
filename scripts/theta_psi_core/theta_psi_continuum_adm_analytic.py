#!/usr/bin/env python3
"""Карточка аналитического непрерывного ADM-вывода рабочей ветви.

Модуль не пытается заменить вариационный вывод общей Θ–Ψ-теории. Он явно
фиксирует минимальный ковариантный класс: пространственно-временная метрика
и полевая метрика G_AB зависят от полей, но не от их скоростей. Для этого
класса проверяются необходимые условия стандартного непрерывного вывода.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def derive_continuum_adm(candidate: dict[str, Any]) -> dict[str, Any]:
    metric_velocity_free = not bool(candidate.get("metric_depends_on_field_velocities", True))
    spacetime_covariant = bool(candidate.get("spacetime_covariant_action", False))
    field_metric_nondegenerate = bool(candidate.get("field_metric_nondegenerate", False))
    boundary_differentiable = bool(candidate.get("boundary_terms_differentiable", False))
    closure = metric_velocity_free and spacetime_covariant and field_metric_nondegenerate and boundary_differentiable
    return {
        "action_class": "S = integral sqrt(-g) [M^2 R/2 - G_AB(phi) g^munu d_mu phi^A d_nu phi^B/2 - V(phi)] + S_boundary",
        "adm_decomposition": {
            "metric": "ds^2 = -N^2 dt^2 + h_ij (dx^i + N^i dt)(dx^j + N^j dt)",
            "extrinsic_curvature": "K_ij = (dot(h_ij) - D_i N_j - D_j N_i)/(2N)",
            "canonical_pairs": "(h_ij, pi^ij), (phi^A, p_A), (N, P_N), (N^i, P_i)",
        },
        "canonical_momenta": {
            "pi": "pi^ij = sqrt(h) M^2 (K^ij - h^ij K)",
            "scalar": "p_A = sqrt(h) G_AB (dot(phi^B) - N^i D_i phi^B)/N",
            "lapse_shift": "P_N = 0 and P_i = 0",
        },
        "constraints": {
            "Hamiltonian": "H_perp = [pi_ij pi^ij - pi^2/2]/(M^2 sqrt(h)) - M^2 sqrt(h) R(h)/2 + G^AB p_A p_B/(2 sqrt(h)) + sqrt(h)[V + G_AB h^ij D_i phi^A D_j phi^B/2]",
            "momentum": "H_i = -2 D_j pi^j_i + p_A D_i phi^A",
            "total_hamiltonian": "H_total = integral [N H_perp + N^i H_i + u P_N + u^i P_i] + boundary charge",
        },
        "dirac_chain": [
            "P_N = 0 and P_i = 0 are primary constraints",
            "preservation of P_N gives H_perp = 0",
            "preservation of P_i gives H_i = 0",
            "preservation of H_perp and H_i gives no new bulk constraints when the algebra closes",
        ],
        "smeared_algebra": {
            "D_D": "{D[xi], D[eta]} = D[[xi, eta]]",
            "D_H": "{D[xi], H[N]} = H[Lie_xi N]",
            "H_H": "{H[N], H[M]} = D[h^ij (N D_j M - M D_j N)]",
        },
        "reduced_symplectic_form": "Omega_red = integral [delta(pi^ij) wedge delta(h_ij) + delta(p_A) wedge delta(phi^A)] on the constraint and gauge surface",
        "conditions": {
            "metric_velocity_free": metric_velocity_free,
            "spacetime_covariant_action": spacetime_covariant,
            "field_metric_nondegenerate": field_metric_nondegenerate,
            "boundary_differentiable": boundary_differentiable,
            "bulk_closure_claim_allowed": closure,
        },
        "status": "analytic_continuum_ADM_closure_conditional" if closure else "analytic_continuum_ADM_closure_conditions_missing",
        "what_is_proved": [
            "структура связей и функций структуры для указанного ковариантного класса",
            "отсутствие новых bulk-связей при выполнении условий",
            "каноническая форма до отдельной gauge-редукции",
        ],
        "what_is_not_proved": [
            "что неизвестная Θ–Ψ-микродинамика принадлежит этому классу",
            "существование глобального фонового решения",
            "глобальная gauge-редукция и контроль всех граничных зарядов",
            "численное значение постоянной Планка",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_continuum_adm_analytic_report.json")
    args = parser.parse_args()
    data = {
        "working_branch": {
            "metric_depends_on_field_velocities": False,
            "spacetime_covariant_action": True,
            "field_metric_nondegenerate": True,
            "boundary_terms_differentiable": True,
        },
        "failed_branch": {
            "metric_depends_on_field_velocities": True,
            "spacetime_covariant_action": True,
            "field_metric_nondegenerate": True,
            "boundary_terms_differentiable": True,
        },
    }
    report = {name: derive_continuum_adm(candidate) for name, candidate in data.items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
