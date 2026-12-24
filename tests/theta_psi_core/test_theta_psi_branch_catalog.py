import json

from theta_psi_branch_catalog import (
    analyze_branch,
    branch_from_dict,
    built_in_branches,
    generate_report,
    load_branches,
)


def test_builtin_catalog_has_three_diagnostic_branches():
    branches = built_in_branches()
    assert len(branches) == 3
    assert {branch.name for branch in branches} == {
        "A_global_clock_common_cone",
        "B_local_clock_two_cones",
        "C_degenerate_clock_branch",
    }


def test_global_branch_has_positive_kinetic_matrix_and_common_cone():
    card = analyze_branch(built_in_branches()[0])
    assert card["kinetic"]["positive_definite"] is True
    assert card["constraints"]["rank"] == 1
    assert card["principal_symbol"]["common_cone"] is True
    assert card["principal_symbol"]["multiple_cones"] is False
    assert card["observations"]["status"] == "passes_declared_observation_contract"


def test_local_branch_exposes_two_cones():
    card = analyze_branch(built_in_branches()[1])
    assert card["kinetic"]["positive_definite"] is True
    assert card["principal_symbol"]["multiple_cones"] is True
    assert card["principal_symbol"]["common_cone"] is False
    assert card["observations"]["status"] == "not_decidable_with_current_parameters"


def test_degenerate_branch_is_not_silently_called_healthy():
    card = analyze_branch(built_in_branches()[2])
    assert card["kinetic"]["degenerate"] is True
    assert card["diagnostic_status"] == "candidate_requires_constraint_analysis"


def test_declared_observation_violation_is_reported():
    branch = built_in_branches()[0]
    violated = branch.__class__(
        **{**branch.__dict__, "observables": {"gw_speed_ratio": 0.9}, "observational_bounds": {"gw_speed_ratio": (1.0, 1.0)}}
    )
    assert analyze_branch(violated)["observations"]["status"] == "excluded_by_declared_observation_contract"


def test_report_is_explicitly_limited():
    report = generate_report()
    assert report["status"] == "finite-dimensional branch diagnostics only"
    assert len(report["limitations"]) == 4
    assert len(report["branches"]) == 3


def test_empty_observation_contract_is_not_called_a_pass():
    card = analyze_branch(built_in_branches()[2])
    assert card["observations"]["status"] == "no_observational_constraints_declared"


def test_json_card_round_trip(tmp_path):
    source = {
        "branches": [
            {
                "name": "custom",
                "clock": "global",
                "connection": "composite",
                "internal_rank": 2,
                "kinetic": [[1, 0], [0, 2]],
                "constraints": [[1, 0]],
                "principal_symbols": [[-1, 1]],
            }
        ]
    }
    path = tmp_path / "branches.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    loaded = load_branches(path)
    assert len(loaded) == 1
    assert loaded[0].name == "custom"
    assert analyze_branch(loaded[0])["kinetic"]["positive_definite"] is True


def test_missing_json_field_is_rejected():
    try:
        branch_from_dict({"name": "incomplete"})
    except ValueError as error:
        assert "отсутствуют поля" in str(error)
    else:
        raise AssertionError("неполная карточка не была отклонена")
