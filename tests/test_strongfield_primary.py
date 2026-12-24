from checks.strongfield_primary import summarize_strongfield_primary


def test_strongfield_primary_returns_finite_local_branch_summary():
    res = summarize_strongfield_primary(theta_c=0.5)
    assert res.ok_finite_local_branch is True
    assert res.classification == "finite_local_clock_branch"
    assert res.n_peak > 1.0
    assert res.z_surface >= 0.0
    assert res.delay_proxy >= 0.0


def test_strongfield_primary_grows_with_compactness():
    lo = summarize_strongfield_primary(theta_c=0.8)
    hi = summarize_strongfield_primary(theta_c=0.5)
    assert hi.z_surface > lo.z_surface
    assert hi.delay_proxy > lo.delay_proxy
    assert hi.n_peak > lo.n_peak
