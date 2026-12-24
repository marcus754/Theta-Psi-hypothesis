from theta_psi_edge_canonical_brackets import analyze


def test_edge_bracket_triplet_is_computed():
    assert len(analyze(4)["actual_brackets"]) == 3


def test_edge_brackets_are_finite():
    assert all(abs(value) < float("inf") for value in analyze(8)["actual_brackets"])


def test_edge_bracket_status_is_recorded():
    assert analyze(4)["status"] == "independent_edge_brackets_computed"


def test_edge_report_keeps_mixed_bracket_limitation():
    assert "смешанная" in " ".join(analyze(4)["limitations"])


def test_edge_brackets_scale_to_larger_lattice():
    assert analyze(16)["sites"] == 16
