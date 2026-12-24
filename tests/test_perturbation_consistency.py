from theory.perturbation_consistency import perturbation_consistency_ledger


def test_perturbation_consistency_ledger_passes_at_nominal_point():
    d = perturbation_consistency_ledger(
        theta=1.2,
        R=0.9,
        a=1.1,
        k=0.7,
        gamma=0.8,
        Q=0.0,
        V0=0.2,
        H=0.5,
        theta_dot=0.03,
        R_dot=0.02,
        Hdot=-0.01,
    )
    assert "S_cov" in d
    assert "g_hat" in d
    assert d["routes_match"]
    assert d["health"]["healthy"]
    assert d["local_checks_pass"]
    assert d["full_mode_count_established"] is False
