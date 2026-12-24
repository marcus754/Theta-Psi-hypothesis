import json
from pathlib import Path

from theta_psi_unified_quantum_routes import derive_unified_routes


def _candidates():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "единый_квантовый_кандидат.json")
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def test_shared_action_makes_all_routes_agree():
    result = derive_unified_routes(_candidates()["complete_relative_candidate"])
    assert result["common_relative_c_omega"] is True
    assert result["all_routes_agree"] is True
    assert result["status"] == "unified_q0_candidate_all_routes_agree"


def test_missing_c_star_keeps_absolute_q0_unknown():
    result = derive_unified_routes(_candidates()["missing_absolute_scale"])
    assert result["absolute_q0"] is None
    assert result["all_routes_agree"] is False
    assert result["hbar_status"] == "not_identified"


def test_sector_mismatch_blocks_universal_q0():
    result = derive_unified_routes(_candidates()["different_sector_invariants"])
    assert result["common_relative_c_omega"] is False
    assert result["absolute_q0"] is None

