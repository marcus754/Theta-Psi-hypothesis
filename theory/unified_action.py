# -*- coding: utf-8 -*-
"""Единый источник формул нового действия Θ–Ψ.

Модуль хранит алгебраическую структуру логарифмической деформации Θ,
положительную квадратичную форму, слабополевые коэффициенты и однородную
редукцию. Старые параметры gamma, m_chi и g_chi_psi сюда не входят.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict

import sympy as sp


@lru_cache(maxsize=1)
def deformation_ledger() -> Dict[str, sp.Expr]:
    """Вывести положительную форму деформации и отношение A=4*kappa."""
    kappa, C0 = sp.symbols("kappa C_0", positive=True, real=True)
    alpha = sp.symbols("alpha", real=True)
    du, dy, shear2 = sp.symbols("du dy shear2", real=True)

    # На изотропной ветви Y имеет собственные значения
    # (-u, u+y, u+y, u+y).
    norm_square = 4 * du**2 + 6 * du * dy + 3 * dy**2 + shear2
    trace_square = (2 * du + 3 * dy) ** 2
    trial = sp.expand(norm_square - alpha * trace_square)
    mixed = trial.coeff(du * dy)
    alpha_value = sp.solve(sp.Eq(mixed, 0), alpha)[0]
    trace_reversed = sp.expand(trial.subs(alpha, alpha_value))
    Q = sp.expand(kappa * trace_reversed + C0 * dy**2)

    A = 4 * kappa
    C = 2 * C0 - 3 * kappa
    return {
        "kappa": kappa,
        "C0": C0,
        "alpha": alpha_value,
        "norm_square": norm_square,
        "trace_square": trace_square,
        "trace_reversed": trace_reversed,
        "Q": Q,
        "A": A,
        "C": C,
        "positivity_condition": sp.StrictGreaterThan(C0, 3 * kappa / 2),
        "status": sp.Symbol("unified_logarithmic_deformation"),
    }


@lru_cache(maxsize=1)
def potential_ledger() -> Dict[str, sp.Expr]:
    """Вернуть потенциал временной границы и точную центральную связь."""
    u, y = sp.symbols("u y", real=True)
    Lambda = sp.symbols("Lambda", positive=True, real=True)
    lambda_c = sp.symbols("lambda_c", real=True)
    V_boundary = Lambda**4 * (2 * (sp.cosh(u) - 1) - u**2)
    central_constraint = lambda_c * y
    return {
        "u": u,
        "y": y,
        "Lambda": Lambda,
        "lambda_c": lambda_c,
        "V_boundary": V_boundary,
        "central_constraint": central_constraint,
        "weak_boundary": sp.series(V_boundary, u, 0, 7),
        "strong_boundary_coefficient": sp.limit(
            sp.exp(-u) * V_boundary, u, sp.oo
        ),
        "status": sp.Symbol("unified_positive_potentials"),
    }


@lru_cache(maxsize=1)
def weak_observable_ledger() -> Dict[str, sp.Expr]:
    """Получить общую нормировку трёх слабополевых наблюдаемых."""
    c, G, kappa, mass, radius, impact, angular_momentum, semi_major = sp.symbols(
        "c G kappa M r R_perp J a", positive=True, real=True
    )
    eccentricity = sp.symbols("e", nonnegative=True, real=True)
    u_weak = sp.symbols("u", real=True)
    A = 4 * kappa
    kappa_match = c**2 / (16 * sp.pi * G)
    A_match = sp.simplify(A.subs(kappa, kappa_match))
    static_energy_coefficient = sp.simplify(A_match * c**2)
    u_far = sp.simplify(mass / (4 * sp.pi * A_match * radius))
    light_bending = sp.simplify(4 * G * mass / (impact * c**2))
    rotation_coefficient = sp.simplify(1 / (8 * sp.pi * kappa_match))
    ray_index = sp.exp(2 * u_far)
    orbital_precession = sp.simplify(
        rotation_coefficient
        * angular_momentum
        / (semi_major**3 * (1 - eccentricity**2) ** sp.Rational(3, 2))
    )
    return {
        "A_from_invariant": A,
        "kappa_match": kappa_match,
        "A_match": A_match,
        "static_energy_coefficient": static_energy_coefficient,
        "u_far": u_far,
        "sigma_far": u_far,
        "ray_index": ray_index,
        "ray_index_linear_coefficient": sp.diff(
            sp.exp(2 * u_weak), u_weak
        ).subs(u_weak, 0),
        "light_bending": light_bending,
        "rotation_coefficient": rotation_coefficient,
        "shift_dipole_coefficient": -rotation_coefficient,
        "orbital_precession": orbital_precession,
        "axis_precession_coefficient": rotation_coefficient / 2,
        "axis_to_orbital_ratio": sp.Rational(1, 2),
        "status": sp.Symbol("unified_weak_observables"),
    }


@lru_cache(maxsize=1)
def homogeneous_reduction_ledger() -> Dict[str, sp.Expr]:
    """Однородная изотропная редукция нового действия.

    Пространственный блок записан как h_ij=exp(2*sigma) delta_ij.
    Дисперсия Psi определяет наблюдаемый масштаб exp(sigma).
    """
    t = sp.symbols("t", real=True)
    u = sp.Function("u")(t)
    sigma = sp.Function("sigma")(t)
    R = sp.Function("R")(t)
    phi = sp.Function("phi")(t)
    kappa, C0, Lambda, m_psi, lambda_psi = sp.symbols(
        "kappa C_0 Lambda m_psi lambda_psi",
        positive=True,
        real=True,
    )
    lambda_c = sp.Function("lambda_c")(t)
    s = sp.exp(-u)
    volume = sp.exp(3 * sigma)
    y = sigma - u
    ydot = sp.diff(y, t)
    udot = sp.diff(u, t)
    Rdot = sp.diff(R, t)
    phidot = sp.diff(phi, t)
    Cbar = C0 - 3 * kappa / 2

    Qdot = 2 * kappa * udot**2 + Cbar * ydot**2
    V_boundary = Lambda**4 * (2 * (sp.cosh(u) - 1) - u**2)
    W = m_psi**2 * R**2 / 2 + lambda_psi * R**4 / 4
    psi_kinetic = (Rdot**2 + R**2 * phidot**2) / (2 * s)
    L = volume * (
        Qdot / s - V_boundary - lambda_c * y
        + psi_kinetic - s * W
    )

    fields = (u, sigma, R, phi)
    momenta = tuple(sp.diff(L, sp.diff(field, t)) for field in fields)
    energy = volume * (
        Qdot / s + V_boundary + lambda_c * y
        + psi_kinetic + s * W
    )

    c, k_comoving, m_mode = sp.symbols(
        "c k_comoving m_mode", positive=True, real=True
    )
    observed_scale = sp.exp(sigma)
    omega_coordinate = s * sp.sqrt(
        m_mode**2 + c**2 * k_comoving**2 / observed_scale**2
    )
    omega_local = sp.simplify(omega_coordinate / s)
    observed_hubble = sp.diff(sigma, t) / s

    tau = sp.symbols("tau", real=True)
    U = sp.Function("U")(tau)
    R_tau = sp.Function("R_tau")(tau)
    phi_tau = sp.Function("phi_tau")(tau)
    a_tau = sp.exp(U)
    H_tau = sp.diff(U, tau)
    V_tau = Lambda**4 * (2 * (sp.cosh(U) - 1) - U**2)
    W_tau = m_psi**2 * R_tau**2 / 2 + lambda_psi * R_tau**4 / 4
    K_tau = (
        sp.diff(R_tau, tau) ** 2
        + R_tau**2 * sp.diff(phi_tau, tau) ** 2
    ) / 2
    central_eom_u = (
        4 * kappa * sp.diff(U, tau, 2)
        + 4 * kappa * H_tau**2
        - 4 * K_tau
        + 2 * W_tau
        + a_tau * (3 * V_tau + sp.diff(V_tau, U))
    )
    central_eom_R = (
        sp.diff(R_tau, tau, 2)
        + 3 * H_tau * sp.diff(R_tau, tau)
        - R_tau * sp.diff(phi_tau, tau) ** 2
        + sp.diff(W_tau, R_tau)
    )
    central_charge = a_tau**3 * R_tau**2 * sp.diff(phi_tau, tau)
    central_energy = (
        a_tau**2 * (2 * kappa * H_tau**2 + K_tau + W_tau)
        + a_tau**3 * V_tau
    )

    def euler(field: sp.Expr) -> sp.Expr:
        return sp.diff(sp.diff(L, sp.diff(field, t)), t) - sp.diff(L, field)

    return {
        "t": t,
        "fields": fields,
        "s": s,
        "volume": volume,
        "y": y,
        "Cbar": Cbar,
        "Qdot": Qdot,
        "V_boundary": V_boundary,
        "lambda_c": lambda_c,
        "central_constraint": y,
        "W": W,
        "L": L,
        "momenta": momenta,
        "energy": energy,
        "eom_u": euler(u),
        "eom_sigma": euler(sigma),
        "eom_R": euler(R),
        "eom_lambda_c": sp.diff(L, lambda_c),
        "phase_charge": momenta[3],
        "observed_scale": observed_scale,
        "local_time_rate": s,
        "omega_coordinate": omega_coordinate,
        "omega_local": omega_local,
        "observed_hubble": observed_hubble,
        "central_observed": {
            "tau": tau,
            "U": U,
            "R": R_tau,
            "phi": phi_tau,
            "a": a_tau,
            "H": H_tau,
            "V_boundary": V_tau,
            "W": W_tau,
            "kinetic_psi": K_tau,
            "eom_u": central_eom_u,
            "eom_R": central_eom_R,
            "phase_charge": central_charge,
            "energy": central_energy,
        },
        "status": sp.Symbol("unified_homogeneous_reduction"),
    }


@lru_cache(maxsize=1)
def unified_action_ledger() -> Dict[str, object]:
    """Собрать канонический реестр нового действия."""
    from theory.constraint_analysis import linear_constraint_ledger

    return {
        "deformation": deformation_ledger(),
        "potentials": potential_ledger(),
        "weak_observables": weak_observable_ledger(),
        "homogeneous": homogeneous_reduction_ledger(),
        "linear_constraints": linear_constraint_ledger(),
        "legacy_parameters_absent": ("gamma", "m_chi", "g_chi_psi"),
        "status": sp.Symbol("unified_theta_psi_action"),
    }
