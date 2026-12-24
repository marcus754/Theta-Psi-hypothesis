from theta_psi_continuum_adm_analytic import derive_continuum_adm


def _working():
    return {
        "metric_depends_on_field_velocities": False,
        "spacetime_covariant_action": True,
        "field_metric_nondegenerate": True,
        "boundary_terms_differentiable": True,
    }


def test_working_branch_satisfies_all_continuum_conditions():
    result = derive_continuum_adm(_working())
    assert result["conditions"]["bulk_closure_claim_allowed"] is True


def test_primary_and_secondary_constraints_are_explicit():
    result = derive_continuum_adm(_working())
    assert len(result["dirac_chain"]) == 4
    assert "H_perp" in result["constraints"]["Hamiltonian"]
    assert "H_i" in result["constraints"]["momentum"]


def test_smeared_algebra_has_three_brackets():
    assert len(derive_continuum_adm(_working())["smeared_algebra"]) == 3


def test_velocity_dependent_metric_blocks_unqualified_closure():
    candidate = dict(_working()); candidate["metric_depends_on_field_velocities"] = True
    assert derive_continuum_adm(candidate)["conditions"]["bulk_closure_claim_allowed"] is False


def test_planck_value_is_not_claimed():
    assert "численное значение постоянной Планка" in derive_continuum_adm(_working())["what_is_not_proved"]
