import math

from theory.optical_metric import (
    CANONICAL_REFRACTIVE_PROFILE,
    CANONICAL_WEAK_FIELD_KAPPA,
    DIAGNOSTIC_REFRACTIVE_PROFILES,
    canonical_clock_index_from_theta,
    canonical_refractive_index_from_theta,
    diagnostic_refractive_index_from_theta,
    isotropic_optical_index,
    isotropic_response_metric,
    optical_metric,
    normalize_timelike,
    tensor_speed_optical_metric,
    refractive_index_from_theta,
    redshift_factor,
    optical_time_of_flight,
    n_finite_ok,
    phi_eff_from_theta_eff,
)


def test_optical_metric_local_frame():
    # Local inertial frame, u=(1,0,0,0)
    u = (1.0, 0.0, 0.0, 0.0)
    n = 1.3
    g = optical_metric(n, u)
    # g00 = 1/n^2, gij = -delta_ij, hence dτ=dt/n for a resting clock.
    assert abs(g[0][0] - 1.0/(n*n)) < 1e-15
    for i in range(1, 4):
        for j in range(1, 4):
            if i == j:
                assert abs(g[i][j] + 1.0) < 1e-15
            else:
                assert abs(g[i][j]) < 1e-15


def test_isotropic_response_separates_clock_and_ray_indices():
    nt, ns = 1.02, 1.03
    g = isotropic_response_metric(nt, ns)
    assert abs(g[0][0] - 1.0 / nt**2) < 1e-15
    assert abs(g[1][1] + ns**2) < 1e-15
    assert abs(isotropic_optical_index(nt, ns) - nt * ns) < 1e-15


def test_equal_weak_temporal_and_spatial_response_gives_factor_two_for_light():
    potential = 1e-7
    nt = 1.0 + potential
    ns = 1.0 + potential
    n_opt = isotropic_optical_index(nt, ns)
    assert abs((n_opt - 1.0) / potential - 2.0) < 1e-6


def test_canonical_clock_and_ray_profiles_have_correct_weak_slopes():
    phi = 1e-7
    theta = math.exp(-phi)
    n_time = canonical_clock_index_from_theta(theta)
    n_opt = canonical_refractive_index_from_theta(theta)
    assert abs((n_time - 1.0) / phi - 1.0) < 1e-6
    assert abs((n_opt - 1.0) / phi - 2.0) < 1e-6
    assert abs(n_opt - n_time**2) < 1e-14


def test_normalize_timelike_and_cT():
    # Non-unit timelike vector should be normalized
    u = (2.0, 0.0, 0.0, 0.0)
    un = normalize_timelike(u)
    assert abs(un[0] - 1.0) < 1e-15
    # Tensor speed from optical metric baseline is luminal
    assert tensor_speed_optical_metric() == 1.0


def test_n_and_redshift_are_finite():
    # Vacuum background: theta = theta_scale should yield n = 1.0
    n_bg = refractive_index_from_theta(1.0, theta_scale=1.0)
    # Slower positive theta should yield larger n.
    n_big = refractive_index_from_theta(1e-6, theta_scale=1.0)
    
    assert abs(n_bg - 1.0) < 1e-12
    assert n_big > 1.0
    
    # Redshift between background and compact region (large theta)
    zfac = redshift_factor(0.1, 1.0, theta_scale=1.0)
    assert zfac > 1.0


def test_canonical_refractive_index_has_no_profile_knob():
    # On background (theta = theta_scale), n should be 1.0
    nbg = canonical_refractive_index_from_theta(1.0, theta_scale=1.0)
    # On the slowing branch, theta below the background gives n > 1.
    n_slower = canonical_refractive_index_from_theta(0.5, theta_scale=1.0)
    
    assert CANONICAL_WEAK_FIELD_KAPPA == 2.0
    assert CANONICAL_REFRACTIVE_PROFILE == "asinh"
    assert DIAGNOSTIC_REFRACTIVE_PROFILES == ("linear", "exp", "tanh2")
    assert abs(nbg - 1.0) < 1e-12
    assert n_slower > nbg


def test_phi_eff_uses_canonical_slowness_orientation():
    # For theta < theta_scale, Phi_eff = ln(theta_scale / theta) > 0.
    phi = phi_eff_from_theta_eff(0.5, theta_scale=1.0)
    assert abs(phi - math.log(2.0)) < 1e-12


def test_profile_overrides_are_diagnostic_only():
    import pytest

    with pytest.warns(DeprecationWarning):
        legacy = refractive_index_from_theta(1.0, theta_scale=1.0, profile="linear")
    diagnostic = diagnostic_refractive_index_from_theta(1.0, theta_scale=1.0, profile="linear")
    assert legacy == diagnostic


def test_optical_time_and_bounds_check():
    dl = [1.0, 2.0, 3.0]
    theta = [0.2, 0.5, 1.0]
    t = optical_time_of_flight(dl, theta, theta_scale=1.0)
    assert t > 0.0
    assert n_finite_ok(theta, theta_scale=1.0)


def test_canonical_branch_rejects_zero_and_opposite_orientation():
    import pytest

    with pytest.raises(ValueError):
        canonical_refractive_index_from_theta(0.0, theta_scale=1.0)
    with pytest.raises(ValueError):
        canonical_refractive_index_from_theta(1.1, theta_scale=1.0)
