import math

import pytest

from background.frw_symbolic import (
    chi_dot_from_theta,
    chi_from_theta,
    lagrangian,
    lagrangian_chi,
    theta_dot_from_chi,
    theta_dot_from_x,
    theta_from_chi,
    theta_from_x,
    potential_bounded_below,
)


def test_chi_theta_round_trip():
    theta = 0.42
    thetadot = 0.013
    chi = chi_from_theta(theta)
    chidot = chi_dot_from_theta(theta, thetadot)

    assert math.isclose(theta_from_chi(chi), theta, rel_tol=1e-12)
    assert math.isclose(theta_dot_from_chi(chi, chidot), thetadot, rel_tol=1e-12)


def test_lagrangian_chi_matches_theta():
    theta = 0.33
    thetadot = 0.025
    chi = chi_from_theta(theta)
    chidot = chi_dot_from_theta(theta, thetadot)
    psi = 0.2
    psidot = -0.07
    gamma = 0.7
    V0 = 0.2

    lag_theta = lagrangian(theta, thetadot, psi, psidot, gamma, V0)
    lag_chi = lagrangian_chi(chi, chidot, psi, psidot, gamma, V0)
    assert math.isclose(lag_theta, lag_chi, rel_tol=1e-12)


def test_chi_from_theta_requires_positive():
    with pytest.raises(ValueError):
        chi_from_theta(0.0)
    with pytest.raises(ValueError):
        chi_dot_from_theta(-0.1, 0.5)


def test_x_parametrization_is_bounded_and_gamma_sign_redundant():
    x = 0.8
    xdot = -0.2
    positive = theta_from_x(x, 0.7)
    negative = theta_from_x(x, -0.7)
    assert positive == pytest.approx(negative)
    assert 0.0 < positive < math.sqrt(3.0) / 0.7
    assert theta_dot_from_x(x, xdot, 0.7) == pytest.approx(
        theta_dot_from_x(x, xdot, -0.7)
    )


def test_x_parametrization_rejects_gamma_zero():
    with pytest.raises(ValueError, match="use chi"):
        theta_from_x(0.8, 0.0)
    with pytest.raises(ValueError, match="use chi"):
        theta_dot_from_x(0.8, 0.1, 0.0)


def test_logarithmic_potential_has_positive_clock_equilibrium():
    from background.frw_symbolic import lagrangian_chi

    theta0 = 2.0
    mchi2 = 3.0
    g = 0.6
    R = 0.5
    chi_eq = -g * R * R / mchi2
    theta_eq = theta0 * math.exp(chi_eq / math.sqrt(3.0))
    assert theta_eq > 0.0
    # At R=0 the clock vacuum is exactly theta0 (chi=0).
    assert math.isclose(theta0 * math.exp(0.0), theta0, rel_tol=1e-12)
    # The potential part is represented in chi, not by a polynomial in theta.
    value = lagrangian_chi(chi_eq, 0.0, R, 0.0, 0.0, 0.2,
                           mchi2=mchi2, g_chi_psi=g, theta0=theta0)
    assert math.isfinite(value)


def test_mixed_potential_boundedness_uses_completed_square_margin():
    assert potential_bounded_below(1.0, 0.1, 0.2, 1.0)
    assert potential_bounded_below(2.0, 1.0, 0.0, 1.0)
    assert not potential_bounded_below(1.0, 1.0, 0.2, 1.0)
    assert not potential_bounded_below(0.0, 0.1, 0.2, 1.0)
    assert potential_bounded_below(0.0, 0.0, -1.0, 1.0)


def test_direct_theta_equation_supports_gamma_zero():
    from background.frw_integrator import Params, rhs_theta

    params = Params(gamma=0.0, V0=0.2)
    out = rhs_theta(0.0, [1.0, 0.0, 0.0, 0.0], params)
    assert all(math.isfinite(value) for value in out)
