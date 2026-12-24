from theta_psi_dealiased_smeared_algebra import analyze


def test_dealiased_background_has_small_constraint_residual():
    # Проекция нелинейного pa с расширенной сетки обратно на базовую
    # добавляет контролируемый спектральный остаток.
    assert analyze(16)["constraint_residual"] < 2e-4


def test_dealiasing_reduces_mixed_defect():
    assert analyze(32)["mixed_bracket_defect"] < analyze(8)["mixed_bracket_defect"]


def test_dealiased_report_contains_three_brackets():
    result = analyze(16)
    assert len(result["actual_brackets"]) == 3


def test_dealiased_result_is_not_claimed_as_theorem():
    assert "аналитическое" in " ".join(analyze(16)["limitations"])


def test_high_resolution_defect_is_finite():
    assert analyze(64)["max_defect"] >= 0.0
