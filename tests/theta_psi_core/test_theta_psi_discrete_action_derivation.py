from theta_psi_discrete_action_derivation import derive_discrete_action


def test_single_action_derives_canonical_momenta():
    result = derive_discrete_action()
    assert set(result["canonical_momenta"]) == {"p_a", "p_R", "p_s"}


def test_lapse_and_shift_have_primary_constraints():
    result = derive_discrete_action()
    assert result["primary_constraints"] == ["p_N = 0", "p_beta = 0"]


def test_shift_variation_gives_momentum_constraint():
    assert derive_discrete_action()["shift_variation_identity"] is True


def test_legendre_transform_splits_into_lapse_and_shift_constraints():
    assert derive_discrete_action()["lapse_coefficient_identity"] is True


def test_unified_derivation_is_not_claimed_as_full_field_proof():
    result = derive_discrete_action()
    assert "замыкание" in " ".join(result["limitations"])
