# -*- coding: utf-8 -*-
"""
Stationary spherically-symmetric compact-star closure for the Θ–Ψ branch.

The independent clock coordinate is

    chi = sqrt(3) * ln(theta/theta_scale),  theta > 0.

The radial functional is written in the same variables as the equations:

    L_stat = 1/2 * I_grad - U(chi, psi) + alpha * F(J_refr),
    I_grad = chi'^2 + w_psi * psi'^2,
    J_refr = Phi_eff * I_grad,  Phi_eff = -chi/sqrt(3),

    U = 1/2*m2*chi^2 + g*chi*psi^2
        + 1/2*V0*psi^2 + 1/4*lambda_R*psi^4,

where the public compatibility parameters identify V0=m2, lambda_R=lam
and g=theta_psi_coupling*lam. The equations are therefore derived in chi,
not obtained by replacing theta by chi in the old polynomial potential.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Iterable

from theory.optical_metric import refractive_index_from_refractive_invariant
from theory.refractive_sector import (
    f_v1,
    f_v1_with_scale,
    f_v1_prime_with_scale,
    f_v1_double_prime_with_scale,
)


@dataclass
class CompactStarParams:
    # Compact branch is on the canonical slowing side theta < theta_scale.
    theta_c: float = 0.5
    m2: float = 1.0
    lam: float = 0.1
    r_max: float = 20.0
    dr: float = 0.02
    theta_scale: float = 1.0
    psi_core_scale: float = 1.0
    psi_grad_weight: float = 1.0
    theta_psi_coupling: float = 1.0
    refractive_strength: float = 1.0
    refractive_j_star: float = 1.0
    kappa_refr: float = 1.0


def _potential_partials(
    chi: float,
    psi: float,
    m2: float,
    lam: float,
    theta_psi_coupling: float,
    _theta_scale: float,
) -> tuple[float, float]:
    """Return dU/dχ and dU/dpsi for the logarithmic potential."""
    g_chi = theta_psi_coupling * lam
    u_chi = m2 * chi + g_chi * psi * psi
    u_psi = m2 * psi + 2.0 * g_chi * chi * psi + lam * psi**3
    return u_chi, u_psi


def _rhs_coupled(
    r: float,
    chi: float,
    chi_prime: float,
    psi: float,
    psi_prime: float,
    m2: float,
    lam: float,
    theta_psi_coupling: float,
    psi_grad_weight: float,
    refractive_strength: float,
    refractive_j_star: float,
    theta_scale: float,
) -> tuple[float, float, float, float]:
    # The independent clock variable is chi; theta is reconstructed positive.
    if (not all(math.isfinite(float(v)) for v in (chi, chi_prime, psi, psi_prime))
            or abs(float(chi)) > 100.0 or abs(float(psi)) > 100.0):
        raise ValueError("stationary logarithmic branch left the finite working domain")
    rr = r if r > 1e-8 else 1e-8
    dchi = chi_prime
    dpsi = psi_prime
    wpsi = max(float(psi_grad_weight), 1e-12)
    alpha = float(refractive_strength)
    i_grad = max(0.0, chi_prime * chi_prime + wpsi * psi_prime * psi_prime)
    phi_eff = -float(chi) / math.sqrt(3.0)
    j_refr = phi_eff * i_grad
    fprime = f_v1_prime_with_scale(j_refr, j_star=refractive_j_star)
    fdouble = f_v1_double_prime_with_scale(j_refr, j_star=refractive_j_star)
    phi_prime = -1.0 / math.sqrt(3.0)
    a = max(1.0 + 2.0 * alpha * phi_eff * fprime, 1e-8)
    a_theta = 2.0 * alpha * phi_prime * (fprime + phi_eff * i_grad * fdouble)
    a_theta_prime = 4.0 * alpha * phi_eff * phi_eff * fdouble * chi_prime
    a_psi_prime = 4.0 * alpha * phi_eff * phi_eff * fdouble * wpsi * psi_prime
    u_theta, u_psi = _potential_partials(
        chi, psi, m2, lam, theta_psi_coupling, theta_scale
    )

    m11 = a + a_theta_prime * chi_prime
    m12 = a_psi_prime * chi_prime
    m21 = a_theta_prime * wpsi * psi_prime
    m22 = wpsi * (a + a_psi_prime * psi_prime)

    rhs1 = -(a_theta * chi_prime * chi_prime + 2.0 * a * chi_prime / rr + u_theta - alpha * fprime * phi_prime * i_grad)
    rhs2 = -(a_theta * wpsi * chi_prime * psi_prime + 2.0 * a * wpsi * psi_prime / rr + u_psi)

    det = m11 * m22 - m12 * m21
    if abs(det) < 1e-10:
        # Fallback to the diagonal weak-coupling limit if the local system degenerates.
        dtheta_prime = rhs1 / max(m11, 1e-8)
        dpsi_prime = rhs2 / max(m22, 1e-8)
    else:
        dtheta_prime = (rhs1 * m22 - rhs2 * m12) / det
        dpsi_prime = (m11 * rhs2 - m21 * rhs1) / det
    return dchi, dtheta_prime, dpsi, dpsi_prime

def solve_compact_star_profile(p: CompactStarParams) -> Dict[str, List[float] | float | bool]:
    if p.theta_c <= 0.0 or p.theta_scale <= 0.0:
        raise ValueError("compact clock branch requires theta_c>0 and theta_scale>0")
    if p.theta_c > p.theta_scale:
        # The opposite branch is not silently mapped to the slowing branch.
        # Return a rejected profile so parameter scans can record the reason.
        return {
            "r": [0.0], "theta": [float(p.theta_c)], "theta_prime": [0.0],
            "psi": [0.0], "psi_prime": [0.0], "phi_eff": [float(-math.log(p.theta_c / p.theta_scale))],
            "i_grad": [0.0], "j_refr": [0.0], "f_refr": [0.0], "n": [0.0],
            "z_surface": -1.0, "delay_proxy": 0.0, "n_peak": 0.0,
            "finite_profile": False, "theta_positive": True, "n_finite": False,
            "asymptotic_theta_error": math.inf, "asymptotic_theta_ok": False,
            "energy_integral": math.inf, "finite_energy": False,
            "outgoing_characteristic_proxy": False, "stationary_branch_ok": False,
            "ok_finite_local_branch": False,
        }
    # The primary branch is the slowing branch: 0 < theta_c <= theta_scale.
    # Do not reflect or otherwise reinterpret a value on the opposite branch.
    theta_c_phys = float(p.theta_c)
    nsteps = max(2, int(p.r_max / p.dr))
    r: List[float] = [0.0]
    chi: List[float] = [math.sqrt(3.0) * math.log(theta_c_phys / p.theta_scale)]
    chi_prime: List[float] = [0.0]
    psi: List[float] = [max(
        float(p.psi_core_scale)
        * abs(theta_c_phys - float(p.theta_scale)),
        1e-9,
    )]
    psi_prime: List[float] = [0.0]

    for i in range(nsteps):
        ri = r[-1]
        ti = chi[-1]
        thi = chi_prime[-1]
        pi = psi[-1]
        ppi = psi_prime[-1]
        h = p.dr

        k1_t, k1_thp, k1_p, k1_pp = _rhs_coupled(
            ri, ti, thi, pi, ppi, p.m2, p.lam, p.theta_psi_coupling,
            p.psi_grad_weight, p.refractive_strength, p.refractive_j_star, p.theta_scale,
        )
        k2_t, k2_thp, k2_p, k2_pp = _rhs_coupled(
            ri + 0.5 * h,
            ti + 0.5 * h * k1_t,
            thi + 0.5 * h * k1_thp,
            pi + 0.5 * h * k1_p,
            ppi + 0.5 * h * k1_pp,
            p.m2,
            p.lam,
            p.theta_psi_coupling,
            p.psi_grad_weight,
            p.refractive_strength,
            p.refractive_j_star,
            p.theta_scale,
        )
        k3_t, k3_thp, k3_p, k3_pp = _rhs_coupled(
            ri + 0.5 * h,
            ti + 0.5 * h * k2_t,
            thi + 0.5 * h * k2_thp,
            pi + 0.5 * h * k2_p,
            ppi + 0.5 * h * k2_pp,
            p.m2,
            p.lam,
            p.theta_psi_coupling,
            p.psi_grad_weight,
            p.refractive_strength,
            p.refractive_j_star,
            p.theta_scale,
        )
        k4_t, k4_thp, k4_p, k4_pp = _rhs_coupled(
            ri + h,
            ti + h * k3_t,
            thi + h * k3_thp,
            pi + h * k3_p,
            ppi + h * k3_pp,
            p.m2,
            p.lam,
            p.theta_psi_coupling,
            p.psi_grad_weight,
            p.refractive_strength,
            p.refractive_j_star,
            p.theta_scale,
        )

        t_next = ti + (h / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)
        thp_next = thi + (h / 6.0) * (k1_thp + 2.0 * k2_thp + 2.0 * k3_thp + k4_thp)
        p_next = pi + (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        pp_next = ppi + (h / 6.0) * (k1_pp + 2.0 * k2_pp + 2.0 * k3_pp + k4_pp)
        r_next = ri + h

        r.append(r_next)
        chi.append(t_next)
        chi_prime.append(thp_next)
        psi.append(max(p_next, 0.0))
        psi_prime.append(pp_next)

    theta = [p.theta_scale * math.exp(ci / math.sqrt(3.0)) for ci in chi]
    theta_prime = [ti * ci / math.sqrt(3.0) for ti, ci in zip(theta, chi_prime)]
    phi_eff = [-ci / math.sqrt(3.0) for ci in chi]
    i_grad = [
        max(0.0, vi * vi + float(p.psi_grad_weight) * wi * wi)
        for vi, wi in zip(chi_prime, psi_prime)
    ]
    j_refr = [ph * ig for ph, ig in zip(phi_eff, i_grad)]
    f_refr = [f_v1_with_scale(jv, j_star=p.refractive_j_star) for jv in j_refr]
    nvals = [
        refractive_index_from_refractive_invariant(jv, kappa_refr=p.kappa_refr)
        for jv in j_refr
    ]
    n_peak = max(nvals) if nvals else 1.0
    z_surface = n_peak - 1.0
    # Trapezoid integral of excess optical path
    delay = 0.0
    for i in range(1, len(r)):
        delay += 0.5 * ((nvals[i - 1] - 1.0) + (nvals[i] - 1.0)) * (r[i] - r[i - 1])

    finite_profile = all(
        math.isfinite(float(v))
        for seq in (theta, theta_prime, psi, psi_prime, phi_eff, i_grad, j_refr, nvals)
        for v in seq
    )
    theta_positive = all(float(v) > 0.0 for v in theta) if finite_profile else False
    n_finite = all(float(v) >= 1.0 and math.isfinite(float(v)) for v in nvals) if finite_profile else False
    asymptotic_theta_error = abs(float(theta[-1]) - float(p.theta_scale)) if finite_profile else math.inf
    asymptotic_theta_ok = asymptotic_theta_error <= max(0.1 * abs(float(p.theta_scale)), 5.0 * float(p.dr))
    g_chi = float(p.theta_psi_coupling) * float(p.lam)
    energy_density = [
        0.5 * chp * chp
        + 0.5 * float(p.psi_grad_weight) * psp * psp
        + 0.5 * float(p.m2) * ch * ch
        + g_chi * ch * ps * ps
        + 0.5 * float(p.m2) * ps * ps
        + 0.25 * float(p.lam) * ps**4
        for ch, chp, ps, psp in zip(chi, chi_prime, psi, psi_prime)
    ] if finite_profile else []
    energy_integral = 0.0
    if energy_density:
        for i in range(1, len(r)):
            shell_prev = 4.0 * math.pi * r[i - 1] ** 2 * energy_density[i - 1]
            shell_now = 4.0 * math.pi * r[i] ** 2 * energy_density[i]
            energy_integral += 0.5 * (shell_prev + shell_now) * (r[i] - r[i - 1])
    finite_energy = math.isfinite(energy_integral)
    outgoing_characteristic_proxy = n_finite and all(float(v) > 0.0 for v in nvals)

    return {
        "r": r,
        "theta": theta,
        "theta_prime": theta_prime,
        "psi": psi,
        "psi_prime": psi_prime,
        "phi_eff": phi_eff,
        "i_grad": i_grad,
        "j_refr": j_refr,
        "f_refr": f_refr,
        "n": nvals,
        "z_surface": z_surface,
        "delay_proxy": delay,
        "n_peak": n_peak,
        "finite_profile": finite_profile,
        "theta_positive": theta_positive,
        "n_finite": n_finite,
        "asymptotic_theta_error": asymptotic_theta_error,
        "asymptotic_theta_ok": asymptotic_theta_ok,
        "energy_integral": energy_integral,
        "finite_energy": finite_energy,
        "outgoing_characteristic_proxy": outgoing_characteristic_proxy,
        "stationary_branch_ok": bool(
            finite_profile
            and theta_positive
            and n_finite
            and asymptotic_theta_ok
            and finite_energy
            and outgoing_characteristic_proxy
        ),
        "ok_finite_local_branch": bool(
            finite_profile
            and theta_positive
            and n_finite
            and finite_energy
            and outgoing_characteristic_proxy
        ),
        "criterion_scope": "finite_local_stationary_branch",
    }


def scan_compact_star_grid(
    theta_c_values: Iterable[float],
    m2_values: Iterable[float],
    lam_values: Iterable[float],
    *,
    r_max: float = 20.0,
    dr: float = 0.02,
    theta_scale: float = 1.0,
) -> List[dict]:
    rows: List[dict] = []
    for tc in theta_c_values:
        for m2 in m2_values:
            for lam in lam_values:
                p = CompactStarParams(
                    theta_c=float(tc),
                    m2=float(m2),
                    lam=float(lam),
                    r_max=r_max,
                    dr=dr,
                    theta_scale=theta_scale,
                )
                out = solve_compact_star_profile(p)
                rows.append(
                    {
                        "theta_c": tc,
                        "m2": m2,
                        "lam": lam,
                        "z_surface": float(out["z_surface"]),
                        "delay_proxy": float(out["delay_proxy"]),
                        "n_peak": float(out["n_peak"]),
                        "ok_finite_local_branch": bool(out["ok_finite_local_branch"]),
                    }
                )
    return rows
