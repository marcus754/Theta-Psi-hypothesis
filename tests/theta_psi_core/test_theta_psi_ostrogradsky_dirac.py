import json
from pathlib import Path

from theta_psi_ostrogradsky_dirac import derive_ostrogradsky


def _branches():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "ostrogradsky_ветви.json")
    return json.loads(path.read_text(encoding="utf-8"))["branches"]


def test_nondegenerate_acceleration_hessian_is_ghost_risky():
    result = derive_ostrogradsky(_branches()["nondegenerate_branch"])
    assert result["hessian_rank"] == 1
    assert result["ghost_status"] == "ghost_risk_non_degenerate_acceleration_hessian"
    assert result["primary_constraints"] == []


def test_degenerate_branch_has_primary_constraint():
    result = derive_ostrogradsky(_branches()["degenerate_branch"])
    assert result["hessian_rank"] == 0
    assert result["primary_constraints"] == ["P_R = 0"]
    assert result["ghost_status"] == "no_ostrogradsky_pair_at_this_order"


def test_boundary_term_is_required_in_both_branches():
    for branch in _branches().values():
        assert derive_ostrogradsky(branch)["boundary_term_required"] is True
