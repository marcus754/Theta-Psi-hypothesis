import numpy as np

from theta_psi_exact_lattice_constraints import (
    analyze_exact_state,
    analyze_inhomogeneous_state,
    exact_constraints,
    exact_homogeneous_state,
    exact_inhomogeneous_state,
)


def test_homogeneous_state_solves_both_constraint_families():
    z = exact_homogeneous_state(8)
    residual = exact_constraints(z, 8)
    assert np.max(np.abs(residual)) < 1e-10


def test_exact_state_remains_exact_at_multiple_resolutions():
    for sites in (4, 6, 16):
        result = analyze_exact_state(sites)
        assert result["state_is_exact_to_tolerance"] is True


def test_constraint_jacobian_has_generic_rank():
    result = analyze_exact_state(8)
    # На однородном состоянии два нулевых пространственных режима делают
    # две локальные связи линейно зависимыми; это ожидаемая вырожденность,
    # а не ошибка решателя.
    assert result["constraint_jacobian_rank"] == 14


def test_poisson_bracket_matrix_is_antisymmetric():
    result = analyze_exact_state(8)
    assert result["bracket_antisymmetry_error"] < 1e-8


def test_result_is_explicitly_labeled_as_lattice_state():
    result = analyze_exact_state(4)
    assert result["status"] == "exact_lattice_constraint_state"
    assert "непрерывной" in " ".join(result["limitations"])


def test_inhomogeneous_state_solves_both_constraint_families():
    z = exact_inhomogeneous_state(16)
    residual = exact_constraints(z, 16, dx=2.0 * np.pi / 16)
    assert np.max(np.abs(residual)) < 1e-10


def test_inhomogeneous_state_has_full_constraint_rank():
    result = analyze_inhomogeneous_state(16)
    assert result["fields_are_inhomogeneous"] is True
    assert result["constraint_jacobian_rank"] == 32


def test_inhomogeneous_state_is_not_the_homogeneous_zero_mode_case():
    result = analyze_inhomogeneous_state(8)
    assert result["constraint_jacobian_rank"] == result["expected_full_constraint_rank"]
