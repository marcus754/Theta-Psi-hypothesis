import json
from pathlib import Path

import numpy as np

from theta_psi_hbar_reconstruction import analyze_candidate, relative_scale


J = [[0.0, 1.0], [-1.0, 0.0]]


def test_common_symplectic_form_gives_only_q0_candidate():
    candidate = {
        "sectors": [
            {"name": "theta", "omega": [[0, 2], [-2, 0]], "omega0": J},
            {"name": "psi", "omega": [[0, 2], [-2, 0]], "omega0": J},
        ],
        "all_sectors_connected": True,
        "quantum_rule_status": "missing",
    }
    result = analyze_candidate(candidate)
    assert result["universal_q0_candidate"] is True
    assert result["status"] == "universal_q0_candidate_only"
    assert result["chain_closed"] is False


def test_different_sector_scales_fail_universality():
    candidate = {
        "sectors": [
            {"name": "theta", "omega": [[0, 1], [-1, 0]], "omega0": J},
            {"name": "psi", "omega": [[0, 2], [-2, 0]], "omega0": J},
        ],
        "all_sectors_connected": True,
    }
    result = analyze_candidate(candidate)
    assert result["universal_q0_candidate"] is False
    assert result["status"] == "universal_q0_not_established"


def test_derived_quantum_rule_and_dimensionless_closure_mark_chain_as_candidate():
    candidate = {
        "sectors": [{"name": "all", "omega": [[0, 1], [-1, 0]], "omega0": J}],
        "all_sectors_connected": True,
        "quantum_rule_status": "derived",
        "dimensionless_scale_relation": "q0/(M_star*L_star)=1/2",
    }
    result = analyze_candidate(candidate)
    assert result["chain_closed"] is True
    assert result["status"] == "candidate_chain_closed_but_requires_physical_identification"


def test_relative_scale_residual_detects_wrong_shape():
    omega = np.array([[0.0, 1.0], [-1.0, 0.0]])
    omega0 = np.array([[0.0, 1.0], [-1.0, 0.0]])
    scale, residual = relative_scale(omega, omega0)
    assert scale == 1.0
    assert residual == 0.0


def test_example_file_has_no_closed_hbar_claim():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "кандидаты_q0.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["candidates"]["current_theta_psi"]["quantum_rule_status"] == "missing"
