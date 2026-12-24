from theta_psi_multimode_spectrum import (
    centralizer_data,
    connection_covariance_error,
    find_exact_sm_branches,
    generate_report,
    sm_anomaly_checks,
    svt_component_count,
)


def test_svt_count():
    c = svt_component_count()
    assert c == {"scalar": 4, "vector": 4, "tensor": 2, "total": 10}


def test_unique_sm_branch():
    branches = find_exact_sm_branches(12)
    assert len(branches) == 1
    assert branches[0].N == 5
    assert branches[0].multiplicities == (3, 2)


def test_sm_dimensions():
    d = centralizer_data((3, 2))
    assert d.stabilizer_dim == 12
    assert d.orbit_dim == 12
    assert d.u1_factors == 1


def test_connection_covariance():
    assert connection_covariance_error(seed=42) < 1e-10


def test_anomalies():
    a = sm_anomaly_checks()
    for key in ["grav2_U1", "U1_cubic", "SU3_sq_U1", "SU2_sq_U1"]:
        assert abs(a[key]) < 1e-12
    assert a["SU2_Witten_mod2"] == 0


def test_full_report():
    assert generate_report()["all_checks_passed"] is True
