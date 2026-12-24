from theta_psi_adm_representation_conditions import analyze_mapping


def test_psi_has_conditional_two_real_field_mapping():
    assert analyze_mapping()["psi_mapping"]["status"] == "conditional_scalar_sector_mapping"


def test_theta_mapping_is_not_falsely_claimed():
    assert analyze_mapping()["theta_mapping"]["status"] == "not_derived"


def test_reduced_theta_eff_is_distinguished_from_full_tensor():
    assert analyze_mapping()["reduced_mapping"]["status"] == "reduced_only"


def test_adm_is_labeled_as_conditional_completion():
    assert analyze_mapping()["adm_completion"]["status"] == "conditional_completion_only"


def test_missing_theta_map_is_explicit():
    assert len(analyze_mapping()["theta_mapping"]["missing"]) == 4
