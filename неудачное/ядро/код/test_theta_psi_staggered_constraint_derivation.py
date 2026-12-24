from theta_psi_staggered_constraint_derivation import derive_edge_constraints


def test_edge_momenta_are_derived():
    result = derive_edge_constraints()
    assert set(result["edge_kinematic_momenta"]) == {"P_a_edge", "P_R_edge", "P_s_edge"}


def test_shift_variation_equals_edge_constraint():
    assert derive_edge_constraints()["shift_variation_identity"] is True


def test_node_assembly_rules_are_present():
    result = derive_edge_constraints()
    assert "P_q_edge" in result["node_momentum_assembly"]
    assert "H_edge" in result["node_lapse_constraint_assembly"]


def test_lapse_and_shift_primary_constraints_are_recorded():
    assert len(derive_edge_constraints()["primary_constraints"]) == 2


def test_checkerboard_limitation_is_explicit():
    assert "checkerboard" in " ".join(derive_edge_constraints()["limitations"])
