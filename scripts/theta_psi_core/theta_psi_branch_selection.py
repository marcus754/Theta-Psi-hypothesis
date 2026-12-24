#!/usr/bin/env python3
"""Фиксация рабочей развилки без выбора единственной теории.

Безопасная ветвь: производная метрика не зависит от временных скоростей.
Альтернатива: velocity-dependent ветвь допускается только как незавершённый
кандидат до доказательства вырожденности высшего гессиана.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def classify_branch(branch: dict[str, Any]) -> dict[str, Any]:
    velocity_metric = bool(branch.get("metric_depends_on_field_velocities", False))
    higher_hessian_rank = int(branch.get("higher_derivative_hessian_rank", 0))
    boundary_ok = bool(branch.get("boundary_terms_and_falloff", False))
    if not velocity_metric and boundary_ok:
        status = "working_safe_branch"
        reason = "metric field-only dependence avoids the tested higher-derivative channel"
    elif velocity_metric and higher_hessian_rank == 0:
        status = "conditional_degenerate_alternative"
        reason = "higher-derivative Hessian is degenerate; secondary consistency is still required"
    else:
        status = "rejected_or_unfinished"
        reason = "higher-derivative ghost risk or missing boundary analysis"
    return {
        "name": branch["name"],
        "status": status,
        "reason": reason,
        "continue_in_parameter_reconstruction": status == "working_safe_branch",
        "required_next_proof": "full continuum constraint algebra and reduced symplectic form",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("рабочие_ветви_ядра.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_branch_selection_report.json")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = {name: classify_branch(branch) for name, branch in data["branches"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
