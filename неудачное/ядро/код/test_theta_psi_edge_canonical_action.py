from theta_psi_edge_canonical_action import analyze


def test_independent_edge_action_has_canonical_pairs():
    assert analyze(8)["canonical_pairs"] == 24


def test_edge_action_legendre_identity_is_exact_to_numerical_precision():
    assert analyze(8)["legendre_residual"] < 1e-10


def test_edge_action_is_regular_for_multiple_sizes():
    assert all(analyze(n)["legendre_residual"] < 1e-10 for n in (4, 6, 16))


def test_edge_action_status_is_recorded():
    assert analyze(4)["status"] == "independent_edge_canonical_action"


def test_node_bridge_limitation_is_explicit():
    assert "узловыми" in " ".join(analyze(8)["limitations"])
