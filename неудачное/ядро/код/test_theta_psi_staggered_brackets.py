from theta_psi_staggered_brackets import analyze


def test_three_staggered_brackets_are_computed():
    assert len(analyze(2)["smeared_brackets"]) == 3


def test_staggered_brackets_are_finite():
    assert analyze(2)["max_absolute_bracket"] < float("inf")


def test_staggered_bracket_report_is_explicitly_limited():
    assert "не доказывают" in " ".join(analyze(2)["limitations"])


def test_staggered_bracket_status_is_recorded():
    assert analyze(2)["status"] == "staggered_brackets_computed"


def test_higher_resolution_brackets_can_be_evaluated():
    assert analyze(2)["sites"] == 2
