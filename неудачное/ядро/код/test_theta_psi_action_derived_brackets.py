from theta_psi_action_derived_brackets import analyze


def test_action_derived_constraints_are_satisfied():
    assert analyze(16)["constraint_residual"] < 1e-10


def test_action_derived_bracket_triplet_is_present():
    result = analyze(16)
    assert len(result["actual_brackets"]) == 3


def test_action_derived_mixed_defect_is_finite():
    assert analyze(32)["mixed_bracket_defect"] >= 0.0


def test_action_derived_result_has_explicit_limitations():
    assert "не доказано" in " ".join(analyze(8)["limitations"])


def test_action_derived_mixed_defect_decreases():
    assert analyze(32)["mixed_bracket_defect"] < analyze(8)["mixed_bracket_defect"]
