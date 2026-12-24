# -*- coding: utf-8 -*-
"""
Исторические символьные средства прежнего однородного сокращения с полями
θ_eff(t) and R(t), where R is the reduced amplitude representative of the
complex energy sector Ψ = R e^{iφ}.

The module keeps the effective homogeneous Lagrangian in reduced amplitude form

    L_eff = 1/2 Kχ(χ) χ̇^2 + 1/2 Ṙ^2 - U(χ,R)

and exposes convenience functions for ρ, p, уравнения движения и преобразование
в каноническую переменную χ = √3 ln θ_eff, чтобы легче видеть физику без
искусственных полюсов.

Notes
-----
- `theta_t` in this file is the FRW scalar reduction `θ_eff(t)` of the
  fundamental tensor clock sector `Θ_{μν}`.
- `R_t` is the reduced homogeneous amplitude representative `R` of the
  complex energy sector `Ψ = R e^{iφ}`; the optional phase is tracked
  separately by the background `Q`-charge.
- Действующее однородное сокращение находится в background.unified_symbolic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import sympy as sp

SQRT3 = math.sqrt(3.0)
sqrt3_sym = sp.sqrt(3)

__all__ = [
    "lagrangian_expr",
    "energy_density_expr",
    "pressure_expr",
    "eom_theta_expr",
    "eom_R_expr",
    "lagrangian",
    "lagrangian_chi",
    "energy_density",
    "pressure",
    "canonical_momenta",
    "chi_from_theta",
    "chi_dot_from_theta",
    "theta_from_chi",
    "theta_dot_from_chi",
    "chi_from_theta_eff",
    "chi_dot_from_theta_eff",
    "theta_eff_from_chi",
    "theta_eff_dot_from_chi",
    "theta_eff_from_x",
    "theta_eff_dot_from_x",
    "potential_bounded_below",
]

# ---------------------------------------------------------------------------
# Symbolic definitions

t = sp.symbols("t", real=True)
theta_t = sp.Function("theta")(t)
R_t = sp.Function("R")(t)
theta_dot_t = sp.diff(theta_t, t)
R_dot_t = sp.diff(R_t, t)
gamma_sym, V0_sym = sp.symbols("gamma V0", real=True)
mchi2_sym, g_chi_psi_sym, lambda_R_sym = sp.symbols(
    "m_chi2 g_chi_psi lambda_R", real=True
)
theta0_sym = sp.symbols("theta_0", positive=True, real=True)

chi_from_theta_expr = sqrt3_sym * sp.log(theta_t / theta0_sym)
potential_expr = (
    sp.Rational(1, 2) * mchi2_sym * chi_from_theta_expr**2
    + g_chi_psi_sym * chi_from_theta_expr * R_t**2
    + sp.Rational(1, 2) * V0_sym * R_t**2
    + sp.Rational(1, 4) * lambda_R_sym * R_t**4
)
lagrangian_expr = (
    sp.Rational(3, 2) * (theta_dot_t / theta_t) ** 2
    + sp.Rational(1, 2) * R_dot_t**2
    - potential_expr
    + sp.Rational(1, 2) * gamma_sym**2 * theta_dot_t**2
)

# Canonical variable definitions
chi_t = sp.Function("chi")(t)
chi_dot_t = sp.diff(chi_t, t)
theta_from_chi_expr = theta0_sym * sp.exp(chi_t / sqrt3_sym)
theta_dot_from_chi_expr = sp.simplify(sp.diff(theta_from_chi_expr, t))

lagrangian_chi_expr = sp.simplify(
    sp.Rational(1, 2) * chi_dot_t**2
    + sp.Rational(1, 2) * R_dot_t**2
    - (
        sp.Rational(1, 2) * mchi2_sym * chi_t**2
        + g_chi_psi_sym * chi_t * R_t**2
        + sp.Rational(1, 2) * V0_sym * R_t**2
        + sp.Rational(1, 4) * lambda_R_sym * R_t**4
    )
    + sp.Rational(1, 2) * gamma_sym**2 * theta_dot_from_chi_expr**2
)

# Minisuperspace energy density and pressure (up to factor a^3)
energy_density_expr = sp.simplify(
    (sp.diff(lagrangian_expr, theta_dot_t) * theta_dot_t)
    + (sp.diff(lagrangian_expr, R_dot_t) * R_dot_t)
    - lagrangian_expr
)
pressure_expr = sp.simplify(lagrangian_expr)


def _euler_lagrange(L, q):
    """Convenience wrapper for Euler–Lagrange equation."""
    return sp.simplify(sp.diff(sp.diff(L, sp.diff(q, t)), t) - sp.diff(L, q))


eom_theta_expr = _euler_lagrange(lagrangian_expr, theta_t)
eom_R_expr = _euler_lagrange(lagrangian_expr, R_t)

# ---------------------------------------------------------------------------
# Numerical helpers (lambdified functions)

theta_sym, thetadot_sym, R_sym, Rdot_sym = sp.symbols(
    "theta thetadot R Rdot", real=True
)

lagrangian_simple = lagrangian_expr.subs(
    {theta_t: theta_sym, theta_dot_t: thetadot_sym, R_t: R_sym, R_dot_t: Rdot_sym}
)
energy_density_simple = energy_density_expr.subs(
    {theta_t: theta_sym, theta_dot_t: thetadot_sym, R_t: R_sym, R_dot_t: Rdot_sym}
)
pressure_simple = pressure_expr.subs(
    {theta_t: theta_sym, theta_dot_t: thetadot_sym, R_t: R_sym, R_dot_t: Rdot_sym}
)

chi_sym, chidot_sym = sp.symbols("chi chidot", real=True)
theta_from_chi_simple = theta0_sym * sp.exp(chi_sym / sqrt3_sym)
theta_dot_from_chi_simple = (theta_from_chi_simple / sqrt3_sym) * chidot_sym
lagrangian_chi_simple = (
    sp.Rational(1, 2) * chidot_sym**2
    + sp.Rational(1, 2) * Rdot_sym**2
    - (
        sp.Rational(1, 2) * mchi2_sym * chi_sym**2
        + g_chi_psi_sym * chi_sym * R_sym**2
        + sp.Rational(1, 2) * V0_sym * R_sym**2
        + sp.Rational(1, 4) * lambda_R_sym * R_sym**4
    )
    + sp.Rational(1, 2) * gamma_sym**2 * theta_dot_from_chi_simple**2
)

_lagrangian_func = sp.lambdify(
    (theta_sym, thetadot_sym, R_sym, Rdot_sym, gamma_sym, V0_sym,
     mchi2_sym, g_chi_psi_sym, lambda_R_sym, theta0_sym),
    lagrangian_simple,
    modules="math",
)
_rho_func = sp.lambdify(
    (theta_sym, thetadot_sym, R_sym, Rdot_sym, gamma_sym, V0_sym,
     mchi2_sym, g_chi_psi_sym, lambda_R_sym, theta0_sym),
    energy_density_simple,
    modules="math",
)
_p_func = sp.lambdify(
    (theta_sym, thetadot_sym, R_sym, Rdot_sym, gamma_sym, V0_sym,
     mchi2_sym, g_chi_psi_sym, lambda_R_sym, theta0_sym),
    pressure_simple,
    modules="math",
)

_lagrangian_chi_func = sp.lambdify(
    (chi_sym, chidot_sym, R_sym, Rdot_sym, gamma_sym, V0_sym,
     mchi2_sym, g_chi_psi_sym, lambda_R_sym, theta0_sym),
    lagrangian_chi_simple,
    modules="math",
)

_pi_theta_func = sp.lambdify(
    (theta_sym, thetadot_sym, gamma_sym),
    sp.diff(lagrangian_simple, thetadot_sym),
    modules="math",
)
_pi_R_func = sp.lambdify(
    (R_sym, Rdot_sym),
    sp.diff(lagrangian_simple, Rdot_sym),
    modules="math",
)


# ---------------------------------------------------------------------------
# Public numerical API

def lagrangian(
    theta: float,
    thetadot: float,
    R: float,
    Rdot: float,
    gamma: float,
    V0: float,
    *,
    mchi2: float = 1.0,
    g_chi_psi: float = 0.1,
    lambda_R: float = 1.0,
    theta0: float = 1.0,
) -> float:
    """Evaluate the minisuperspace Lagrangian L_eff."""
    return float(_lagrangian_func(theta, thetadot, R, Rdot, gamma, V0,
                                  mchi2, g_chi_psi, lambda_R, theta0))


def lagrangian_chi(
    chi: float,
    chidot: float,
    R: float,
    Rdot: float,
    gamma: float,
    V0: float,
    *,
    mchi2: float = 1.0,
    g_chi_psi: float = 0.1,
    lambda_R: float = 1.0,
    theta0: float = 1.0,
) -> float:
    """Лагранжиан в логарифмической переменной χ.

    Первый кинетический блок нормирован канонически; полный коэффициент
    кинетики остаётся полевой величиной из-за члена γ²(∂θ)².
    """
    return float(
        _lagrangian_chi_func(chi, chidot, R, Rdot, gamma, V0,
                             mchi2, g_chi_psi, lambda_R, theta0)
    )


def energy_density(
    theta: float,
    thetadot: float,
    R: float,
    Rdot: float,
    gamma: float,
    V0: float,
    *,
    mchi2: float = 1.0,
    g_chi_psi: float = 0.1,
    lambda_R: float = 1.0,
    theta0: float = 1.0,
) -> float:
    """Energy density ρ (without the overall a^3 factor)."""
    return float(_rho_func(theta, thetadot, R, Rdot, gamma, V0,
                           mchi2, g_chi_psi, lambda_R, theta0))


def pressure(
    theta: float,
    thetadot: float,
    R: float,
    Rdot: float,
    gamma: float,
    V0: float,
    *,
    mchi2: float = 1.0,
    g_chi_psi: float = 0.1,
    lambda_R: float = 1.0,
    theta0: float = 1.0,
) -> float:
    """Pressure p = L_eff (again up to a^3)."""
    return float(_p_func(theta, thetadot, R, Rdot, gamma, V0,
                         mchi2, g_chi_psi, lambda_R, theta0))


@dataclass
class CanonicalMomenta:
    pi_theta: float
    pi_R: float


def canonical_momenta(
    theta: float,
    thetadot: float,
    R: float,
    Rdot: float,
    gamma: float,
) -> CanonicalMomenta:
    """
    Return canonical momenta (π_θ, π_Ψ) corresponding to L_eff.

    π_θ = ∂L/∂θ̇,  π_R = ∂L/∂Ṙ.
    """
    pi_theta = float(_pi_theta_func(theta, thetadot, gamma))
    pi_R = float(_pi_R_func(R, Rdot))
    return CanonicalMomenta(pi_theta=pi_theta, pi_R=pi_R)


def potential_bounded_below(
    mchi2: float,
    g_chi_psi: float,
    V0: float,
    lambda_R: float,
    *,
    atol: float = 1e-12,
) -> bool:
    """Check whether the polynomial U(chi, R) is bounded from below.

    For mchi2 > 0, completing the square in chi leaves the effective
    quartic coefficient lambda_R - 2*g_chi_psi**2/mchi2.
    """
    if mchi2 < -atol:
        return False
    if mchi2 > atol:
        quartic_margin = lambda_R - 2.0 * g_chi_psi**2 / mchi2
        if quartic_margin < -atol:
            return False
        return quartic_margin > atol or V0 >= -atol
    if abs(g_chi_psi) > atol:
        return False
    if lambda_R < -atol:
        return False
    return lambda_R > atol or V0 >= -atol


def chi_from_theta(theta: float, theta0: float = 1.0) -> float:
    """Canonical logarithmic variable; θ must stay positive."""
    if theta <= 0.0:
        raise ValueError("theta must be positive to define χ = √3 ln θ")
    if theta0 <= 0.0:
        raise ValueError("theta0 must be positive")
    return SQRT3 * math.log(theta / theta0)


def chi_dot_from_theta(theta: float, thetadot: float) -> float:
    if theta <= 0.0:
        raise ValueError("theta must be positive to define χ̇ = √3 θ̇/θ")
    return SQRT3 * (thetadot / theta)


def theta_from_chi(chi: float, theta0: float = 1.0) -> float:
    """Inverse of χ; returns the positive θ that generated χ."""
    if theta0 <= 0.0:
        raise ValueError("theta0 must be positive")
    return theta0 * math.exp(chi / SQRT3)


def theta_dot_from_chi(chi: float, chidot: float, theta0: float = 1.0) -> float:
    """Derivative θ̇ expressed through χ and its derivative."""
    return theta_from_chi(chi, theta0) * chidot / SQRT3


def chi_from_theta_eff(theta_eff: float, theta0: float = 1.0) -> float:
    """Alias for χ(θ_eff)."""
    return chi_from_theta(theta_eff, theta0)


def chi_dot_from_theta_eff(theta_eff: float, theta_eff_dot: float) -> float:
    """Alias for χ̇(θ_eff, θ̇_eff)."""
    return chi_dot_from_theta(theta_eff, theta_eff_dot)


def theta_eff_from_chi(chi: float, theta0: float = 1.0) -> float:
    """Alias for θ_eff(χ)."""
    return theta_from_chi(chi, theta0)


def theta_eff_dot_from_chi(chi: float, chidot: float, theta0: float = 1.0) -> float:
    """Alias for θ̇_eff(χ, χ̇)."""
    return theta_dot_from_chi(chi, chidot, theta0)


# ---------------------------------------------------------------------------
# Utility: equation of motion in the x-variable


def theta_from_x(x: float, gamma: float) -> float:
    """Map x to the bounded positive branch of theta_eff.

    This is not a chart of the whole half-line theta_eff > 0.  For x > 0 it
    covers only 0 < theta_eff < sqrt(3)/abs(gamma).  The gamma=0 branch must be
    evolved in chi directly.
    """
    if gamma == 0.0:
        raise ValueError("x parametrization requires non-zero gamma; use chi for gamma=0")
    return (SQRT3 / abs(gamma)) * math.tanh(x)


def theta_dot_from_x(x: float, xdot: float, gamma: float) -> float:
    if gamma == 0.0:
        raise ValueError("x parametrization requires non-zero gamma; use chi for gamma=0")
    return (SQRT3 / abs(gamma)) * (1.0 / math.cosh(x) ** 2) * xdot


def theta_eff_from_x(x: float, gamma: float) -> float:
    """Alias for θ_eff(x, γ)."""
    return theta_from_x(x, gamma)


def theta_eff_dot_from_x(x: float, xdot: float, gamma: float) -> float:
    """Alias for θ̇_eff(x, ẋ, γ)."""
    return theta_dot_from_x(x, xdot, gamma)


def x_eom_rhs(x: float, xdot: float, H: float, gamma: float, *, R: float = 0.0,
              theta0: float = 1.0, mchi2: float = 1.0,
              g_chi_psi: float = 0.1) -> float:
    """
    Right-hand side for ẍ on the bounded branch
    x = artanh(abs(γ) θ / √3).

    Derived from the positive logarithmic coordinate and the full kinetic
    coefficient Kχχ = 1 + γ²θ²/3.  The old equation with a denominator
    ``1 - γ²θ²/3`` was inconsistent with the stated Lagrangian.
    """
    if x <= 0.0:
        raise ValueError("x must be positive because theta_eff must be positive")
    s = math.sinh(x)
    c = math.cosh(x)
    tanh = math.tanh(x)
    A = SQRT3 / (s * c)  # dχ/dx
    theta = theta_from_x(x, gamma)
    K = 1.0 + tanh * tanh
    K_chi = 2.0 * tanh * tanh / (SQRT3 * K)
    chi = SQRT3 * math.log(theta / theta0)
    u_chi = mchi2 * chi + g_chi_psi * R * R
    return (-3.0 * H * xdot
            + (1.0 / tanh + tanh - 0.5 * K_chi * A) * xdot * xdot
            - u_chi / (K * A))


# ---------------------------------------------------------------------------
# CLI helper

def _pretty(expr) -> str:
    return sp.pretty(expr, use_unicode=False)


if __name__ == "__main__":
    print("L_eff(theta) =")
    print(_pretty(lagrangian_expr))
    print("\nEnergy density rho =")
    print(_pretty(energy_density_expr))
    print("\nPressure p =")
    print(_pretty(pressure_expr))
    print("\nEuler-Lagrange for theta:")
    print(_pretty(eom_theta_expr))
    print("\nEuler-Lagrange for R:")
    print(_pretty(eom_R_expr))
