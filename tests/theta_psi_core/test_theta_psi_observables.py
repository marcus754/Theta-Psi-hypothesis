import json
from pathlib import Path

from theta_psi_observables import evaluate_branch, generate_report


def _branch_report():
    path = Path(__file__).parents[2] / "results" / "theta_psi_core" / "рабочие_ветви_отчёт.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_metric_branch_has_derived_gw_speed_in_range():
    result = evaluate_branch(_branch_report()["branches"][0])
    assert result["observables"]["gw_speed_difference"]["value"] == 0.0
    assert result["observables"]["gw_speed_difference"]["status"] == "passes"


def test_local_branch_is_not_declared_observationally_valid():
    result = evaluate_branch(_branch_report()["branches"][1])
    assert result["overall_status"] == "underdetermined"
    assert result["observables"]["ppn_gamma_minus_one"]["status"] == "unknown"


def test_report_contains_sources_and_unknown_state():
    report = generate_report(_branch_report())
    assert report["contract"]["gw_speed_difference"]["source"]
    assert report["contract"]["ppn_gamma_minus_one"]["source"]
    assert report["branches"][1]["overall_status"] == "underdetermined"

