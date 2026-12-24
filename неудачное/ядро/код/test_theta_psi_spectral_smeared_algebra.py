from theta_psi_spectral_smeared_algebra import analyze


def test_spectral_background_satisfies_constraints():
    assert analyze(16)["constraint_residual"] < 1e-10


def test_spectral_mixed_bracket_is_smaller_at_higher_resolution():
    assert analyze(32)["mixed_bracket_defect"] < analyze(8)["mixed_bracket_defect"]


def test_spectral_report_contains_all_three_brackets():
    result = analyze(16)
    assert len(result["actual_brackets"]) == 3
    assert len(result["expected_brackets"]) == 3


def test_spectral_result_is_labeled_as_diagnostic():
    assert analyze(16)["status"] == "spectral_algebra_diagnostic"


def test_spectral_limit_has_small_mixed_defect():
    assert analyze(64)["mixed_bracket_defect"] < analyze(8)["mixed_bracket_defect"] / 4.0
