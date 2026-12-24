from theta_psi_lattice_continuum_convergence import convergence_report, run_resolution


def test_central_difference_converges_at_second_order():
    report = convergence_report([8, 16, 32, 64])
    assert 1.8 < report["estimated_orders"]["derivatives"] < 2.2


def test_gradient_energy_converges():
    report = convergence_report([8, 16, 32, 64])
    assert report["estimated_orders"]["gradient_energy"] > 1.7


def test_momentum_density_converges():
    report = convergence_report([8, 16, 32, 64])
    assert report["estimated_orders"]["momentum_density"] > 1.7


def test_physical_symplectic_form_remains_full_rank():
    report = convergence_report([8, 16, 32])
    assert report["physical_form_rank_is_full"] is True


def test_single_resolution_has_expected_dimension():
    result = run_resolution(16)
    assert result["physical_sector_dimension"] == 32
    assert result["physical_sector_symplectic_rank"] == 32
