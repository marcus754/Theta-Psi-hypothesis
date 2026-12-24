# -*- coding: utf-8 -*-
"""
Исторические средства прежней условной оптической модели Θ–Ψ.

Baseline: a single universal index n(θ) induces an effective (optical) metric
    g̃_{μν} = η_{μν} + (n(θ)^(-2) − 1) u_μ u_ν,
where u_μ is a unit timelike 4-vector constructed from θ (local clock) and
η_{μν} = diag(1, -1, -1, -1) is the Minkowski metric in local inertial frame.

This module exposes:
- optical_metric(n_time, u): construct the purely temporal part of g̃_{μν}.
- isotropic_response_metric(n_time, n_space): local static response with
  independent temporal and spatial projections of the same Θ response.
- isotropic_optical_index(n_time, n_space): null-ray index n_opt=n_time*n_space.
- normalize_timelike(u): return u normalized w.r.t. η so that η(u,u)=+1.
- tensor_speed_optical_metric(): return c_T^2=1 for the assumed EH completion.

Действующий световой вывод записан непосредственно из главного символа Ψ в
docs/02_динамика/световой_и_вращательный_отклики.md.
"""
from __future__ import annotations

import math
import warnings
from typing import Iterable, Sequence, Tuple


ETA = ( (1.0, 0.0, 0.0, 0.0),
        (0.0,-1.0, 0.0, 0.0),
        (0.0, 0.0,-1.0, 0.0),
        (0.0, 0.0, 0.0,-1.0) )


def _eta_contract(u: Sequence[float], v: Sequence[float]) -> float:
    return (
        ETA[0][0]*u[0]*v[0] + ETA[1][1]*u[1]*v[1]
        + ETA[2][2]*u[2]*v[2] + ETA[3][3]*u[3]*v[3]
    )


def normalize_timelike(u: Sequence[float]) -> Tuple[float, float, float, float]:
    """Normalize u so that η(u,u)=+1 (timelike unit) if possible."""
    s = _eta_contract(u, u)
    if s <= 0.0:
        raise ValueError("Vector is not timelike w.r.t. η")
    scale = (s) ** 0.5
    return (u[0]/scale, u[1]/scale, u[2]/scale, u[3]/scale)


def optical_metric(n_time: float, u: Sequence[float]) -> Tuple[Tuple[float, ...], ...]:
    """Return g̃_{μν} = η_{μν} + (n_time^-2-1) u_μ u_ν.

    u is treated as covariant components in the local inertial frame.
    With signature (+---) and comoving u=(1,0,0,0), this gives
    g̃_00=1/n² and therefore dτ=dt/n, as required by the canonical
    clock convention.
    """
    n_value = float(n_time)
    if not math.isfinite(n_value) or n_value <= 0.0:
        raise ValueError("n must be finite and positive")
    a = 1.0 / (n_value * n_value) - 1.0
    uu = (
        (u[0]*u[0], u[0]*u[1], u[0]*u[2], u[0]*u[3]),
        (u[1]*u[0], u[1]*u[1], u[1]*u[2], u[1]*u[3]),
        (u[2]*u[0], u[2]*u[1], u[2]*u[2], u[2]*u[3]),
        (u[3]*u[0], u[3]*u[1], u[3]*u[2], u[3]*u[3]),
    )
    return tuple(
        tuple(ETA[i][j] + a*uu[i][j] for j in range(4)) for i in range(4)
    )


def isotropic_response_metric(
    n_time: float,
    n_space: float,
) -> Tuple[Tuple[float, ...], ...]:
    """Return the local static isotropic response metric.

    ``ds² = dt²/n_time² - n_space² (dx²+dy²+dz²)``.

    The two factors are projections of one effective Θ response, not two new
    physical substances.  A resting clock has ``dτ=dt/n_time`` while a null
    ray has ``dt=n_time*n_space*dl``.  Keeping them distinct prevents the
    clock index from being silently identified with the full ray index.
    """
    nt = float(n_time)
    ns = float(n_space)
    if not math.isfinite(nt) or nt <= 0.0:
        raise ValueError("n_time must be finite and positive")
    if not math.isfinite(ns) or ns <= 0.0:
        raise ValueError("n_space must be finite and positive")
    return (
        (1.0 / (nt * nt), 0.0, 0.0, 0.0),
        (0.0, -(ns * ns), 0.0, 0.0),
        (0.0, 0.0, -(ns * ns), 0.0),
        (0.0, 0.0, 0.0, -(ns * ns)),
    )


def isotropic_optical_index(n_time: float, n_space: float) -> float:
    """Return the coordinate optical index of the isotropic response."""
    # Reuse metric validation so this helper cannot admit a different branch.
    isotropic_response_metric(n_time, n_space)
    return float(n_time) * float(n_space)


def _phi_eff_from_theta(theta: float, theta_scale: float) -> float:
    """
    Smooth nonnegative weak-field proxy built from theta.

    Canonical slowing-branch definition: Phi_eff = ln(theta_scale / theta).
    The numerical profile uses its absolute value away from that branch so the
    diagnostic API remains smooth and keeps n >= 1.
    """
    eps = 1e-12
    # Normalizing theta by theta_scale so that x=1 is the background (vacuum).
    x = float(theta) / max(float(theta_scale), eps)
    # Canonical slowing branch: theta < theta_scale gives Phi_eff > 0.
    val = math.log(1.0 / max(x, eps))
    # Outside the slowing branch this is a numerical diagnostic regularization.
    return math.sqrt(val * val + eps * eps) - eps


def _canonical_phi_eff_from_theta(theta: float, theta_scale: float) -> float:
    """Exact canonical slowing branch Φ_eff=ln(theta_scale/theta)."""
    theta_value = float(theta)
    scale_value = float(theta_scale)
    if scale_value <= 0.0:
        raise ValueError("theta_scale must be > 0")
    if theta_value <= 0.0:
        raise ValueError("theta must be > 0 on the physical branch")
    if theta_value > scale_value:
        raise ValueError("canonical slowing branch requires theta <= theta_scale")
    return math.log(scale_value / theta_value)


CANONICAL_WEAK_FIELD_KAPPA = 2.0
CANONICAL_REFRACTIVE_PROFILE = "asinh"
DIAGNOSTIC_REFRACTIVE_PROFILES = ("linear", "exp", "tanh2")


def _refractive_index_from_theta_profile(
    theta: float,
    *,
    theta_scale: float = 1.0,
    kappa_wf: float = 2.0,
    profile: str = CANONICAL_REFRACTIVE_PROFILE,
) -> float:
    """Internal profile family. Noncanonical profiles are diagnostics only."""
    if theta_scale <= 0.0:
        raise ValueError("theta_scale must be > 0")
    phi_eff = _phi_eff_from_theta(theta, theta_scale)
    prof = str(profile).strip().lower()
    if prof == "linear":
        return 1.0 + float(kappa_wf) * phi_eff
    if prof == "asinh":
        return 1.0 + float(kappa_wf) * math.asinh(phi_eff)
    if prof == "exp":
        return 1.0 + float(kappa_wf) * (1.0 - math.exp(-phi_eff))
    if prof == "tanh2":
        s = math.tanh(float(theta) / float(theta_scale))
        return 1.0 + float(kappa_wf) * (s * s)
    raise ValueError(f"Unknown profile for refractive_index_from_theta: {profile}")


def canonical_refractive_index_from_theta(
    theta: float,
    *,
    theta_scale: float = 1.0,
) -> float:
    """Canonical weak-field index fixed before data-facing fits."""
    phi_eff = _canonical_phi_eff_from_theta(theta, theta_scale)
    return math.exp(CANONICAL_WEAK_FIELD_KAPPA * math.asinh(phi_eff))


def canonical_clock_index_from_theta(
    theta: float,
    *,
    theta_scale: float = 1.0,
) -> float:
    """Clock factor N_t with the Newtonian weak-field normalization.

    The canonical refractive profile is the full ray index ``n_opt`` and has
    slope two.  Under the minimal isotropic weak-field closure its temporal
    and spatial projections are equal, so ``N_t=sqrt(n_opt)`` and has slope
    one.  Equality beyond the matched weak-field sector remains an ansatz
    until derived from the tensor Θ equations.
    """
    phi_eff = _canonical_phi_eff_from_theta(theta, theta_scale)
    return math.exp(math.asinh(phi_eff))


def diagnostic_refractive_index_from_theta(
    theta: float,
    *,
    theta_scale: float = 1.0,
    kappa_wf: float = 2.0,
    profile: str = CANONICAL_REFRACTIVE_PROFILE,
) -> float:
    """Diagnostic index family for scans; not a canonical prediction."""
    return _refractive_index_from_theta_profile(
        theta,
        theta_scale=theta_scale,
        kappa_wf=kappa_wf,
        profile=profile,
    )


def refractive_index_from_theta(
    theta: float,
    *,
    theta_scale: float = 1.0,
    kappa_wf: float = CANONICAL_WEAK_FIELD_KAPPA,
    profile: str | None = None,
) -> float:
    """Backward-compatible wrapper around the canonical weak-field index.

    Passing a profile or noncanonical kappa is diagnostic-only and emits a
    warning so data-facing code cannot silently treat it as canonical.
    """
    if profile is None and float(kappa_wf) == CANONICAL_WEAK_FIELD_KAPPA:
        return canonical_refractive_index_from_theta(theta, theta_scale=theta_scale)
    prof = CANONICAL_REFRACTIVE_PROFILE if profile is None else str(profile)
    warnings.warn(
        "profile/kappa_wf overrides are diagnostic-only; use "
        "canonical_refractive_index_from_theta for canonical predictions",
        DeprecationWarning,
        stacklevel=2,
    )
    return diagnostic_refractive_index_from_theta(
        theta,
        theta_scale=theta_scale,
        kappa_wf=kappa_wf,
        profile=prof,
    )


def refractive_index_from_refractive_invariant(
    j_refr: float,
    *,
    kappa_refr: float = 1.0,
) -> float:
    """Refractive index from J_refr without a physical ceiling parameter."""
    j = max(0.0, float(j_refr))
    return 1.0 + float(kappa_refr) * math.asinh(j)


def phi_eff_from_theta_eff(theta_eff: float, theta_scale: float = 1.0) -> float:
    """Public helper for canonical Φ_eff on the physical slowing branch."""
    return _canonical_phi_eff_from_theta(theta_eff, theta_scale)


def redshift_factor(
    theta_emit: float,
    theta_obs: float,
    *,
    theta_scale: float = 1.0,
) -> float:
    """Return 1+z = N_t,emit/N_t,obs for the clock response."""
    nt_emit = canonical_clock_index_from_theta(theta_emit, theta_scale=theta_scale)
    nt_obs = canonical_clock_index_from_theta(theta_obs, theta_scale=theta_scale)
    return nt_emit / nt_obs


def redshift_factor_theta_eff(
    theta_eff_emit: float,
    theta_eff_obs: float,
    *,
    theta_scale: float = 1.0,
) -> float:
    """Alias for redshift_factor with explicit θ_eff naming."""
    return redshift_factor(
        theta_eff_emit,
        theta_eff_obs,
        theta_scale=theta_scale,
    )


def optical_time_of_flight(
    dl: Iterable[float],
    theta_path: Iterable[float],
    *,
    theta_scale: float = 1.0,
) -> float:
    """Compute t = Σ n(theta_i) * dl_i for a discretized path."""
    dls = list(dl)
    thetas = list(theta_path)
    if len(dls) != len(thetas):
        raise ValueError("dl and theta_path must have equal length")
    return sum(
        refractive_index_from_theta(th, theta_scale=theta_scale) * dli
        for dli, th in zip(dls, thetas)
    )


def optical_time_of_flight_theta_eff(
    dl: Iterable[float],
    theta_eff_path: Iterable[float],
    *,
    theta_scale: float = 1.0,
) -> float:
    """Alias for optical_time_of_flight with explicit θ_eff naming."""
    return optical_time_of_flight(
        dl,
        theta_eff_path,
        theta_scale=theta_scale,
    )


def n_finite_ok(
    theta_values: Iterable[float],
    *,
    theta_scale: float = 1.0,
) -> bool:
    """Validate that n(theta) stays finite and above unity on a set of values."""
    for th in theta_values:
        nval = refractive_index_from_theta(th, theta_scale=theta_scale)
        if not math.isfinite(nval) or nval < 1.0:
            return False
    return True


def n_finite_ok_theta_eff(
    theta_eff_values: Iterable[float],
    *,
    theta_scale: float = 1.0,
) -> bool:
    """Alias for n_finite_ok with explicit θ_eff naming."""
    return n_finite_ok(theta_eff_values, theta_scale=theta_scale)


def tensor_speed_optical_metric() -> float:
    """Return c_T²=1 for the assumed, not derived, EH completion."""
    return 1.0
