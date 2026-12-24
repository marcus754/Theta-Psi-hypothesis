from checks.finite_branch import finite_branch_from_n_values, finite_branch_from_theta


def test_finite_branch_from_n_values_basic():
    assert finite_branch_from_n_values([1.0, 2.0, 10.0])
    assert not finite_branch_from_n_values([])
    assert not finite_branch_from_n_values([1.0, float("inf")])


def test_finite_branch_from_theta():
    theta = [0.1, 0.2, 0.5, 1.0]
    res = finite_branch_from_theta(theta, theta_scale=1.0)
    assert res["ok_finite_local_branch"]
    assert res["n_min"] >= 1.0
    assert res["n_peak"] >= res["n_min"]
    assert res["criterion_scope"] == "finite_sampled_local_branch"


def test_finite_branch_rejects_zero_or_opposite_branch():
    assert not finite_branch_from_theta([0.0, 0.1], theta_scale=1.0)["ok_finite_local_branch"]
    assert not finite_branch_from_theta([0.5, 1.1], theta_scale=1.0)["ok_finite_local_branch"]
