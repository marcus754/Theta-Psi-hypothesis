from checks.ppn_full import compute_ppn_from_isotropic_expansion, compute_ppn_params
import pytest


def test_ppn_full_defaults_to_gr_values():
    # In the baseline (EH gravity), expect GR values when c_theta = 0.0
    res = compute_ppn_params(gamma_model=1.0, theta0=0.1, c_theta=0.0)
    assert abs(res.gamma - 1.0) < 1e-15
    assert abs(res.beta - 1.0) < 1e-15
    assert res.derived_from_theta_psi is False
    assert res.status == "conditional_isotropic_weak_expansion"


def test_ppn_full_temporal_only_exposes_missing_spatial_response():
    res = compute_ppn_params(
        gamma_model=1.0,
        theta0=0.1,
        coupling_type="temporal_only",
    )
    assert res.gamma == 0.0
    assert res.beta == 1.0


def test_ppn_full_rejects_conformal_shortcut():
    with pytest.raises(ValueError):
        compute_ppn_params(
            gamma_model=1.0,
            theta0=0.1,
            coupling_type="conformal",
        )


def test_ppn_mapping_comes_from_temporal_and_spatial_coefficients():
    res = compute_ppn_from_isotropic_expansion(
        clock_linear=2.0,
        clock_quadratic=2.0,
        spatial_linear=1.0,
    )
    assert res.gamma == 0.5
    assert res.beta == 1.0


def test_ppn_rejects_singular_or_invalid_diagnostic_inputs():
    with pytest.raises(ValueError):
        compute_ppn_from_isotropic_expansion(
            clock_linear=0.0,
            clock_quadratic=0.5,
            spatial_linear=1.0,
        )
    with pytest.raises(ValueError):
        compute_ppn_params(
            gamma_model=1.0,
            theta0=0.1,
            n_of_theta=lambda _theta: float("nan"),
        )
