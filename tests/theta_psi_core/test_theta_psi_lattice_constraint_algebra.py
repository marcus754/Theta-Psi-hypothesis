from theta_psi_lattice_constraint_algebra import convergence, sample_algebra


def test_lattice_has_local_hamiltonian_and_momentum_constraints():
    result = sample_algebra(4, samples=3)
    assert result["constraint_count"] == 8
    assert result["minimum_gradient_rank"] > 0


def test_poisson_bracket_is_numerically_antisymmetric():
    result = sample_algebra(4, samples=3)
    assert result["maximum_bracket_antisymmetry_error"] < 1e-8


def test_closure_diagnostic_is_reported_not_assumed():
    result = sample_algebra(4, samples=3)
    assert result["closure_test"] == "diagnostic_fit_not_a_continuum_theorem"
    assert result["maximum_closure_fit_residual"] >= 0


def test_lattice_convergence_runs_at_multiple_sizes():
    runs = convergence([4, 6, 8])
    assert [run["sites"] for run in runs] == [4, 6, 8]
    assert all(run["constraint_count"] == 2 * run["sites"] for run in runs)
