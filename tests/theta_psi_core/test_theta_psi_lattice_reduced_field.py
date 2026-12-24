from theta_psi_lattice_reduced_field import reduce_lattice


def test_lattice_reduction_keeps_two_fields_per_site():
    result = reduce_lattice(4)
    assert result["physical_dimension_matches"] is True


def test_lattice_reduced_form_is_nondegenerate_at_regular_sample():
    result = reduce_lattice(4)
    assert result["reduced_symplectic_nondegenerate"] is True


def test_all_conditions_have_expected_generic_rank():
    result = reduce_lattice(6)
    assert result["condition_jacobian_rank"] == 4 * 6


def test_tangent_basis_satisfies_linearized_conditions():
    result = reduce_lattice(8)
    assert result["tangent_residual"] < 1e-6


def test_report_marks_result_as_lattice_not_continuum_theorem():
    result = reduce_lattice(4)
    assert "непрерывный предел" in " ".join(result["limitations"])
