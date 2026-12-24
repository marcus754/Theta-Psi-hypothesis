import numpy as np

from theta_psi_staggered_hamiltonian import analyze, hamiltonian, kinetic_matrix, momenta


def test_staggered_legendre_map_is_regular_on_tested_backgrounds():
    for sites in (8, 16):
        result = analyze(sites)
        assert result["regular_legendre_map"] is True


def test_staggered_legendre_transform_is_consistent():
    assert analyze(16)["legendre_residual"] < 1e-8


def test_shift_changes_hamiltonian():
    assert abs(analyze(8)["shift_constraint_value"]) > 1e-8


def test_hamiltonian_is_finite():
    n = 8; q = np.ones(3 * n); q[:n] = 1.4; p = momenta(q, np.zeros(3 * n), np.ones(n), np.zeros(n), n, 2.0 * np.pi / n)
    assert np.isfinite(hamiltonian(q, p, np.ones(n), np.zeros(n), n, 2.0 * np.pi / n))


def test_result_states_remaining_algebra_limitation():
    assert "алгебра" in " ".join(analyze(8)["limitations"])
