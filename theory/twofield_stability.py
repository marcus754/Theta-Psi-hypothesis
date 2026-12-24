# -*- coding: utf-8 -*-
"""
Исторические проверки устойчивости прежнего двухполевого сектора Θ–Ψ.

These helpers provide one compact place to check whether the current reduced
canon passes the health conditions needed before fit:

1. FRW homogeneous sector:
   K = diag(3/theta^2 + gamma^2, 1)
   G = diag(c_theta^2 K_theta, c_psi^2)

2. Stationary radial strong-field sector:
   local quasilinear 2x2 operator derived from
       L_stat = 1/2 I_grad - U(theta, psi) + alpha F(J_refr)

Действующие условия устойчивости находятся в theory.unified_action.
"""
from __future__ import annotations

import math
from typing import Dict

from theory.optical_metric import phi_eff_from_theta_eff
from theory.refractive_sector import f_v1_prime_with_scale, f_v1_double_prime_with_scale


def frw_stability_conditions(
    theta: float,
    gamma: float,
    *,
    ctheta2: float = 1.0,
    cpsi2: float = 1.0,
    mtheta2: float = 0.0,
    V0: float = 0.0,
    mchi2: float = 1.0,
    g_chi_psi: float = 0.1,
    lambda_R: float = 1.0,
    theta0: float = 1.0,
    R: float = 0.0,
) -> Dict[str, float | bool]:
    """Return minimal FRW no-ghost / no-gradient / no-tachyon diagnostics."""
    th = float(theta)
    if abs(th) < 1e-12:
        raise ValueError("theta too close to zero for reduced FRW stability check")
    k_theta = 3.0 / (th * th) + float(gamma) * float(gamma)
    k_psi = 1.0
    g_theta = float(ctheta2) * k_theta
    g_psi = float(cpsi2)
    no_ghost = (k_theta > 0.0) and (k_psi > 0.0)
    no_gradient_instability = (g_theta > 0.0) and (g_psi > 0.0)
    if float(mtheta2) != 0.0:
        h_theta = float(mtheta2)
        h_cross = 0.0
        h_R = float(V0)
    else:
        if th <= 0.0 or theta0 <= 0.0:
            raise ValueError("theta and theta0 must be positive")
        chi = math.sqrt(3.0) * math.log(th / float(theta0))
        u_chi = float(mchi2) * chi + float(g_chi_psi) * float(R) ** 2
        h_theta = (3.0 * float(mchi2) - math.sqrt(3.0) * u_chi) / (th * th)
        h_cross = 2.0 * math.sqrt(3.0) * float(g_chi_psi) * float(R) / th
        h_R = (float(V0) + 2.0 * float(g_chi_psi) * chi
               + 3.0 * float(lambda_R) * float(R) ** 2)
    hessian_det = h_theta * h_R - h_cross * h_cross
    m2 = float(mchi2)
    g2 = float(g_chi_psi)
    global_bounded = bool(m2 > 0.0 and float(lambda_R) >= 2.0 * g2 * g2 / m2)
    no_tachyon = (h_theta >= 0.0) and (h_R >= 0.0) and (hessian_det >= -1e-12)
    return {
        "k_theta": k_theta,
        "k_psi": k_psi,
        "g_theta": g_theta,
        "g_psi": g_psi,
        "potential_hessian_theta": h_theta,
        "potential_hessian_cross": h_cross,
        "potential_hessian_R": h_R,
        "potential_hessian_det": hessian_det,
        "potential_globally_bounded": global_bounded,
        "no_ghost": no_ghost,
        "no_gradient_instability": no_gradient_instability,
        "no_tachyon": no_tachyon,
        "no_extra_modes": bool(no_ghost and no_gradient_instability),
    }


def stationary_operator_coefficients(
    *,
    theta: float,
    theta_prime: float,
    psi_prime: float,
    psi_grad_weight: float = 1.0,
    refractive_strength: float = 1.0,
    refractive_j_star: float = 1.0,
    theta_scale: float = 1.0,
) -> Dict[str, float]:
    """Return local coefficients of the quasilinear radial operator."""
    wpsi = max(float(psi_grad_weight), 1e-12)
    alpha = float(refractive_strength)
    if float(theta) <= 0.0 or float(theta_scale) <= 0.0:
        raise ValueError("theta and theta_scale must be positive")
    # The stationary equations are written in chi.  Keep the old argument
    # names at the public boundary and convert the supplied physical slope.
    chi = math.sqrt(3.0) * math.log(float(theta) / float(theta_scale))
    chi_prime = math.sqrt(3.0) * float(theta_prime) / float(theta)
    phi_eff = -chi / math.sqrt(3.0)
    eps = 1e-12
    scale = max(float(theta_scale), eps)
    phi_prime = -1.0 / math.sqrt(3.0)
    i_grad = max(0.0, chi_prime ** 2 + wpsi * float(psi_prime) ** 2)
    j_refr = phi_eff * i_grad
    fp = f_v1_prime_with_scale(j_refr, j_star=refractive_j_star)
    fpp = f_v1_double_prime_with_scale(j_refr, j_star=refractive_j_star)
    a = 1.0 + 2.0 * alpha * phi_eff * fp
    a_theta = 2.0 * alpha * phi_prime * (fp + phi_eff * i_grad * fpp)
    a_theta_prime = 4.0 * alpha * phi_eff * phi_eff * fpp * chi_prime
    a_psi_prime = 4.0 * alpha * phi_eff * phi_eff * fpp * wpsi * float(psi_prime)
    m11 = a + a_theta_prime * float(theta_prime)
    m12 = a_psi_prime * float(theta_prime)
    m21 = a_theta_prime * wpsi * float(psi_prime)
    m22 = wpsi * (a + a_psi_prime * float(psi_prime))
    det = m11 * m22 - m12 * m21
    return {
        "phi_eff": phi_eff,
        "phi_prime": phi_prime,
        "chi": chi,
        "chi_prime": chi_prime,
        "i_grad": i_grad,
        "j_refr": j_refr,
        "fprime": fp,
        "fdouble": fpp,
        "a": a,
        "a_theta": a_theta,
        "a_theta_prime": a_theta_prime,
        "a_psi_prime": a_psi_prime,
        "m11": m11,
        "m12": m12,
        "m21": m21,
        "m22": m22,
        "det": det,
        "wpsi": wpsi,
    }


def stationary_stability_conditions(**kwargs) -> Dict[str, float | bool]:
    """Return minimal ellipticity / positivity diagnostics for the radial sector."""
    d = stationary_operator_coefficients(**kwargs)
    d["positive_refr_gain"] = bool(d["a"] > 0.0)
    d["elliptic"] = bool(d["m11"] > 0.0 and d["m22"] > 0.0 and d["det"] > 0.0)
    d["no_extra_modes"] = bool(d["positive_refr_gain"] and d["elliptic"])
    return d


def stability_ledger(
    theta: float,
    gamma: float,
    *,
    theta_prime: float = 0.0,
    psi_prime: float = 0.0,
    ctheta2: float = 1.0,
    cpsi2: float = 1.0,
    mtheta2: float = 0.0,
    V0: float = 0.0,
    mchi2: float = 1.0,
    g_chi_psi: float = 0.1,
    lambda_R: float = 1.0,
    theta0: float = 1.0,
    R: float = 0.0,
    psi_grad_weight: float = 1.0,
    refractive_strength: float = 1.0,
    refractive_j_star: float = 1.0,
    theta_scale: float = 1.0,
) -> Dict[str, float | bool | Dict[str, float | bool]]:
    """Return a combined FRW/stationary health ledger.

    The ledger is intentionally explicit so the repo can check one boolean:
    the reduced sector is acceptable only if both background and stationary
    diagnostics are healthy.
    """
    frw = frw_stability_conditions(
        theta=theta,
        gamma=gamma,
        ctheta2=ctheta2,
        cpsi2=cpsi2,
        mtheta2=mtheta2,
        V0=V0,
        mchi2=mchi2,
        g_chi_psi=g_chi_psi,
        lambda_R=lambda_R,
        theta0=theta0,
        R=R,
    )
    stationary = stationary_stability_conditions(
        theta=theta,
        theta_prime=theta_prime,
        psi_prime=psi_prime,
        psi_grad_weight=psi_grad_weight,
        refractive_strength=refractive_strength,
        refractive_j_star=refractive_j_star,
        theta_scale=theta_scale,
    )
    no_ghost = bool(frw["no_ghost"])
    no_gradient = bool(frw["no_gradient_instability"])
    no_tachyon = bool(frw["no_tachyon"])
    no_extra_modes = bool(frw["no_extra_modes"] and stationary["no_extra_modes"])
    globally_bounded = bool(frw["potential_globally_bounded"])
    healthy = bool(no_ghost and no_gradient and no_tachyon and no_extra_modes and globally_bounded)
    return {
        "frw": frw,
        "stationary": stationary,
        "no_ghost": no_ghost,
        "no_gradient_instability": no_gradient,
        "no_tachyon": no_tachyon,
        "potential_globally_bounded": globally_bounded,
        "no_extra_modes": no_extra_modes,
        "healthy": healthy,
    }
