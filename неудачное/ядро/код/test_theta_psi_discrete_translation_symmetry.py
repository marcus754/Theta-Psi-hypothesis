from theta_psi_discrete_translation_symmetry import analyze


def test_translation_symmetry_variation_is_computed():
    assert "uniform_lapse_translation_variation" in analyze(4)


def test_translation_symmetry_defect_is_finite():
    assert analyze(8)["absolute_symmetry_defect"] < float("inf")


def test_symmetry_result_is_explicitly_limited_to_fixed_lattice():
    assert "фиксированной решётке" in " ".join(analyze(4)["limitations"])


def test_symmetry_status_is_recorded():
    assert analyze(4)["status"] == "discrete_translation_symmetry_tested"


def test_larger_resolution_can_be_tested():
    assert analyze(16)["sites"] == 16
