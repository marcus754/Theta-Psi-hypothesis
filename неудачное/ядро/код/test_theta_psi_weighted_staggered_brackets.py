from theta_psi_weighted_staggered_brackets import analyze


def test_weighted_bracket_triplet_is_computed():
    assert len(analyze(2)["smeared_brackets"]) == 3


def test_weighted_brackets_are_finite():
    assert analyze(2)["max_absolute_bracket"] < float("inf")


def test_weighted_bracket_status_is_recorded():
    assert analyze(2)["status"] == "weighted_staggered_brackets_computed"


def test_weighted_bracket_report_keeps_continuum_limitation():
    assert "не проверен" in " ".join(analyze(2)["limitations"])


def test_weight_is_used_in_bracket_diagnostic():
    assert analyze(2)["weight"] == 0.75
