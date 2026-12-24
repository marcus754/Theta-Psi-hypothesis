import json
from pathlib import Path

import numpy as np

from theta_psi_reduced_symplectic import (
    analyze_candidate,
    canonical_form,
    derive_constraint_surface_basis,
    reduce_sector,
)


def test_canonical_form_is_antisymmetric():
    omega = canonical_form(2, scale=3.0)
    assert omega.shape == (4, 4)
    assert np.allclose(omega + omega.T, 0.0)


def test_second_class_pair_is_removed_by_physical_basis():
    sector = {
        "name": "reduced",
        "omega": canonical_form(2).tolist(),
        "constraints": [[1, 0, 0, 0], [0, 1, 0, 0]],
        "physical_basis": [[0, 0], [0, 0], [1, 0], [0, 1]],
    }
    result = reduce_sector(sector)
    assert result["second_class_rank"] == 2
    assert result["first_class_rank"] == 0
    assert result["physical_constraints_residual"] == 0.0
    assert result["reduced_nondegenerate"] is True


def test_second_class_physical_basis_can_be_derived_automatically():
    sector = {
        "name": "automatic",
        "omega": canonical_form(2).tolist(),
        "constraints": [[1, 0, 0, 0], [0, 1, 0, 0]],
        "reference_form": [[0, 1], [-1, 0]],
    }
    result = reduce_sector(sector)
    assert result["physical_basis_source"] == "derived_from_constraint_surface"
    assert result["physical_basis_dimension"] == 2
    assert result["reduced_nondegenerate"] is True


def test_first_class_constraint_leaves_degenerate_reduction():
    constraints = np.array([[1.0, 0.0, 0.0, 0.0]])
    basis = derive_constraint_surface_basis(constraints, 4)
    sector = {
        "name": "first_class_like",
        "omega": canonical_form(2).tolist(),
        "constraints": constraints.tolist(),
        "physical_basis": basis.tolist(),
        "reference_form": [[0, 1], [-1, 0]],
    }
    result = reduce_sector(sector)
    assert result["first_class_rank"] == 1
    assert result["reduced_nondegenerate"] is False


def test_current_candidate_has_common_scale_but_not_universal_status():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "карточки_редукции.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    result = analyze_candidate(data["candidates"]["same_scale_but_unconnected"])
    assert result["common_relative_scale"] == 2.0
    assert result["universal_q0_candidate"] is True


def test_different_sector_scales_are_detected():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "карточки_редукции.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    result = analyze_candidate(data["candidates"]["different_scales"])
    assert result["universal_q0_candidate"] is False
    assert result["common_relative_scale"] is None


def test_report_card_has_reduced_forms():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "карточки_редукции.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    result = analyze_candidate(data["candidates"]["same_scale_but_unconnected"])
    assert len(result["sectors"]) == 2
    assert result["sectors"][0]["reduced_rank"] == 2
