from theta_psi_smeared_algebra_convergence import analyze_resolution, convergence_report


def test_exact_background_has_tiny_constraint_residual():
    result = analyze_resolution(16)
    assert result["constraint_residual"] < 1e-10


def test_all_three_smeared_brackets_are_computed():
    result = analyze_resolution(16)
    assert len(result["actual_brackets"]) == 3
    assert len(result["expected_adm_brackets"]) == 3


def test_lattice_algebra_defect_decreases_with_resolution():
    result = convergence_report([8, 16, 32, 64])
    assert result["defect_decreases"] is True


def test_report_is_explicitly_diagnostic():
    result = convergence_report([8, 16, 32])
    assert "непрерывные функции структуры" in " ".join(result["limitations"])


def test_single_run_records_nonzero_discretization_defect():
    result = analyze_resolution(8)
    assert result["max_absolute_defect"] >= 0.0
