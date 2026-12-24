from theta_psi_weighted_staggered_action import analyze


def test_weighted_action_has_full_kinetic_rank():
    assert all(analyze(n)["regular"] for n in (4, 6, 8))


def test_weighted_action_legendre_transform_is_consistent():
    assert analyze(4)["legendre_residual"] < 1e-8


def test_weighted_action_removes_checkerboard_deficiency():
    result = analyze(8)
    assert result["kinetic_rank"] == result["kinetic_dimension"]


def test_weight_is_recorded():
    assert analyze(4)["weight"] == 0.75


def test_weighted_action_status_is_regular():
    assert analyze(6)["status"] == "weighted_staggered_action_regular"
