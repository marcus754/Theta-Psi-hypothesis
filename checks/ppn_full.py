# -*- coding: utf-8 -*-
"""
Post-Newtonian (PPN) diagnostic for the Θ–Ψ setup.

Summary and stance
- Observables in weak, static, isotropic fields are encoded by PPN parameters
  (γ_PPN, β_PPN, ...). In Solar-System regimes they match GR to high precision.
- The formulas below compare a direct weak expansion of the temporal and
  spatial Θ-response with PPN notation.  They are conditional diagnostics,
  because the coefficients are not yet derived from the full Θ–Ψ action.

Optical-metric rationale is documented in
docs/02_динамика/световой_и_вращательный_отклики.md.
- A purely temporal metric ds²=dt²/n²-dx² has no spatial PPN response and
  therefore gives γ=0 at leading order.  A conformal factor does not bend null
  curves.  Recovering the observed light response requires a derived spatial
  projection in addition to the clock projection.

API
- compute_ppn_params(...) returns the conditional isotropic weak-field match.
- compute_ppn_from_optical_metric(...) is a convenience alias to emphasize the
    explicitly conditional baseline and may be extended once the Θ equations
    derive both temporal and spatial weak-field coefficients.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Optional


@dataclass
class PPNParams:
    gamma: float = 1.0
    beta: float = 1.0
    derived_from_theta_psi: bool = False
    status: str = "conditional_isotropic_weak_expansion"


def compute_ppn_from_isotropic_expansion(
    *,
    clock_linear: float,
    clock_quadratic: float,
    spatial_linear: float,
) -> PPNParams:
    """Map ``N_t=1+aU+bU²`` and ``N_s=1+sU`` to PPN coefficients.

    With the observed Newtonian potential ``U_N=aU`` and signature ``(+---)``:
    ``gamma=s/a`` and ``beta=(3a²-2b)/(2a²)``.
    """
    a = float(clock_linear)
    b = float(clock_quadratic)
    s = float(spatial_linear)
    if not all(math.isfinite(value) for value in (a, b, s)):
        raise ValueError("weak-field coefficients must be finite")
    if a == 0.0:
        raise ValueError("clock_linear must be nonzero to define U_N")
    return PPNParams(
        gamma=s / a,
        beta=(3.0 * a * a - 2.0 * b) / (2.0 * a * a),
    )


def compute_ppn_from_optical_metric(
    *,
    n_of_theta: Optional[Callable[[float], float]] = None,
    theta0: float | None = None,
    c_theta: float = 0.0,
    coupling_type: str = "isotropic",
) -> PPNParams:
    r"""
    Условное слабополевое сопоставление проекций одного Θ-отклика.

    ``isotropic`` использует рабочий профиль ``N_t=exp(asinh U)`` и
    ``N_s=(1+c_theta)U+...``. ``temporal_only`` ставит ``N_s=1`` и тем самым
    явно показывает ``gamma=0``. Конформная попытка отвергается, поскольку она
    не меняет нулевые кривые и не описывает требуемое линзирование.
    """
    if n_of_theta is not None and theta0 is not None:
        A0 = float(n_of_theta(float(theta0))**2)
        if not math.isfinite(A0) or A0 <= 0.0:
            raise ValueError("n(theta0)^2 must be finite and positive")

    c_value = float(c_theta)
    if not math.isfinite(c_value):
        raise ValueError("c_theta must be finite")
    ctype = str(coupling_type).strip().lower()
    if ctype == "isotropic":
        spatial_linear = 1.0 + c_value
    elif ctype in {"temporal_only", "gordon"}:
        spatial_linear = 0.0
    elif ctype == "conformal":
        raise ValueError("conformal coupling cannot supply the required null-ray response")
    else:
        raise ValueError(f"Unknown coupling_type: {coupling_type}")
    return compute_ppn_from_isotropic_expansion(
        clock_linear=1.0,
        clock_quadratic=0.5,
        spatial_linear=spatial_linear,
    )


def compute_ppn_params(
    *,
    gamma_model: float,
    theta0: float,
    grad_theta: float = 0.0,
    psi0: float = 0.0,
    anisotropic_stress: float = 0.0,
    n_of_theta: Optional[Callable[[float], float]] = None,
    c_theta: float = 0.0,
    coupling_type: str = "isotropic",
) -> PPNParams:
    """
    Условные PPN-параметры слабого статического изотропного отклика.
    """
    _ = grad_theta, psi0
    if not math.isfinite(float(theta0)) or float(theta0) <= 0.0:
        raise ValueError("theta0 must be finite and positive")
    if float(anisotropic_stress) != 0.0:
        raise ValueError("isotropic PPN mapping does not accept anisotropic stress")
    ctype = str(coupling_type).strip().lower()
    if ctype == "isotropic":
        if n_of_theta is not None:
            value = float(n_of_theta(float(theta0)))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError("n(theta0) must be finite and positive")
        return compute_ppn_from_isotropic_expansion(
            clock_linear=1.0,
            clock_quadratic=0.5,
            spatial_linear=float(gamma_model) + float(c_theta),
        )
    return compute_ppn_from_optical_metric(
        n_of_theta=n_of_theta,
        theta0=theta0,
        c_theta=c_theta,
        coupling_type=ctype,
    )
