import json
from pathlib import Path

from theta_psi_continuum_constraint_algebra import derive_formal_algebra


def _candidates():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "условия_непрерывной_алгебры.json")
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def test_covariant_scalar_mixing_preserves_formal_closure():
    result = derive_formal_algebra(_candidates()["covariant_mixing"])
    assert result["covariant_scalar_mixing_preserves_closure"] is True
    assert result["poisson_brackets"]["H_H"].startswith("D[")


def test_boundary_terms_are_required_for_unqualified_status():
    result = derive_formal_algebra(_candidates()["covariant_mixing"])
    assert result["status"] == "conditional_formal_closure"
    result = derive_formal_algebra(_candidates()["with_boundaries"])
    assert result["status"] == "formal_ADM_algebra_closed"


def test_velocity_dependent_metric_blocks_formal_closure_claim():
    result = derive_formal_algebra(_candidates()["velocity_dependent_metric"])
    assert result["covariant_scalar_mixing_preserves_closure"] is False
    assert result["status"] == "conditional_formal_closure"
