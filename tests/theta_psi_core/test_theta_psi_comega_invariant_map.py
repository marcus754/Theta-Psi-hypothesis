import json
from pathlib import Path

import numpy as np

from theta_psi_comega_invariant_map import analyze_candidate, invariants, relative_c_omega


def test_positive_theta_invariants_are_computed():
    values = invariants([[2.0, 0.0], [0.0, 2.0]], [1.0, 0.0])
    assert values["I_psi"] == 1.0
    assert values["I_theta_trace"] == 2.0
    assert values["I_theta_det_root"] == 2.0


def test_relative_c_omega_uses_declared_invariant_ansatz():
    values = {"I_psi": 2.0, "I_theta_trace": 2.0, "I_theta_det_root": 2.0}
    assert relative_c_omega(values, {"I_psi": 1, "I_theta_trace": 0, "I_theta_det_root": 0}) == 2.0


def test_same_invariants_give_common_relative_scale():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "инвариантные_карточки_cOmega.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    result = analyze_candidate(data["candidates"]["same_invariants"])
    assert result["common_relative_c_Omega"] is True
    assert result["c_star_status"] == "undetermined_common_dimensionful_scale"
    assert result["hbar_status"] == "not_derived"


def test_different_invariants_can_break_universality():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "инвариантные_карточки_cOmega.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    result = analyze_candidate(data["candidates"]["different_invariants"])
    assert result["common_relative_c_Omega"] is False


def test_non_positive_theta_is_rejected():
    try:
        invariants([[1.0, 0.0], [0.0, -1.0]], [1.0])
    except ValueError:
        pass
    else:
        raise AssertionError("неположительная Theta не была отклонена")
