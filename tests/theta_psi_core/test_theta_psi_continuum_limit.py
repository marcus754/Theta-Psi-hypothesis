from theta_psi_continuum_limit import constraint_convergence, derivative_convergence


def test_central_difference_has_second_order_convergence():
    result = derivative_convergence([8, 16, 32, 64])
    assert result["second_order_expected"] is True
    assert result["estimated_order"] > 1.5


def test_constraint_runs_are_finite():
    result = constraint_convergence([4, 6, 8])
    assert result["finite_and_small"] is True
    assert len(result["runs"]) == 3


def test_continuum_closure_is_not_overclaimed():
    result = constraint_convergence([4, 6, 8])
    assert result["continuum_closure_proved"] is False
