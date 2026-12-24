import numpy as np

from theta_psi_causal_reflection_properties import analyze_matrix, analyze_reflection, corrected_reflection


def test_corrected_reflection_has_lorentzian_signature():
    result = analyze_matrix(np.diag([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 0.4, 0.2, 0.1]))
    assert result["corrected_signature"] == [1, 3]


def test_corrected_reflection_is_nondegenerate():
    result = analyze_matrix(np.diag([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 0.4, 0.2, 0.1]))
    assert result["corrected_nondegenerate"] is True


def test_raw_unscaled_formula_is_not_always_lorentzian():
    result = analyze_reflection()["raw_formula_counterexample"]
    assert result["raw_formula_signature"] != [1, 3]


def test_corrected_formula_is_written_explicitly():
    assert "Theta^alpha beta" in analyze_reflection()["generic_test"]["corrected_formula"]


def test_dynamic_origin_of_direction_remains_open():
    assert "не доказано происхождение" in " ".join(analyze_reflection()["limitations"])


def test_all_six_meaning_checks_are_present():
    assert len(analyze_reflection()["six_meaning_checks"]) == 6
