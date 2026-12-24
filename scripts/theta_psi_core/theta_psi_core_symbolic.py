#!/usr/bin/env python3
"""Symbolic checks for the minimal Theta–Psi dynamical core.

The module verifies the pieces that can be established without assuming a
specific nonlinear strong-field response:

1. ADM velocity Hessian and its four lapse/shift null directions.
2. Dirac count for the algebraic parent-action auxiliaries (Theta, lambda).
3. Quadratic high-frequency principal symbol of the tensor, amplitude,
   phase-clock and CP^(N-1) internal modes.
4. The stress-free flat-clock no-go: P = P_Y = 0 for Y > 0.
5. Invertibility of the disformal Theta <-> g map on random regular samples.

This is not a numerical fit.  It is a reproducible algebraic diagnostic for
18_core_dynamics_and_constraints.md.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp


@dataclass(frozen=True)
class ConstraintCount:
    complex_components: int
    gravity_configuration_variables: int
    gravity_first_class_constraints: int
    parent_auxiliary_configuration_variables: int
    parent_second_class_constraints: int
    gravity_physical_dof: int
    matter_physical_dof: int
    parent_auxiliary_physical_dof: int
    total_physical_dof: int


def parent_constraint_count(complex_components: int = 2) -> ConstraintCount:
    """Count physical modes in the regular parent representation.

    Gravity is counted in ADM variables (h_ij, N, N^i): 10 configuration
    variables and eight first-class constraints (four primary + four
    secondary).  A complex N-plet has 2N real configuration degrees of
    freedom when its kinetic matrix is regular.

    The parent fields Theta_{mu nu} and lambda^{mu nu} add 20 configuration
    variables.  Their 40 phase-space dimensions are removed by 40
    second-class constraints:
      p_lambda = 0, C_{mu nu} = 0, p_Theta = 0, lambda = 0.
    """
    if complex_components < 1:
        raise ValueError("complex_components must be >= 1")

    grav_q = 10
    grav_first = 8
    grav_dof = (2 * grav_q - 2 * grav_first) // 2

    aux_q = 20
    aux_second = 40
    aux_dof = (2 * aux_q - aux_second) // 2

    matter_dof = 2 * complex_components
    return ConstraintCount(
        complex_components=complex_components,
        gravity_configuration_variables=grav_q,
        gravity_first_class_constraints=grav_first,
        parent_auxiliary_configuration_variables=aux_q,
        parent_second_class_constraints=aux_second,
        gravity_physical_dof=grav_dof,
        matter_physical_dof=matter_dof,
        parent_auxiliary_physical_dof=aux_dof,
        total_physical_dof=grav_dof + matter_dof + aux_dof,
    )


def adm_velocity_hessian() -> tuple[sp.Matrix, int, list[sp.Matrix]]:
    """Return the flat-background ADM Hessian including lapse/shift velocities.

    The ordering is
      (Ndot, N1dot, N2dot, N3dot,
       h11dot, h22dot, h33dot, h12dot, h13dot, h23dot).

    Only the Einstein-Hilbert kinetic combination K_ij K^ij - K^2 is needed
    to expose the primary lapse/shift constraints.
    """
    M2 = sp.symbols("M2", positive=True)
    velocities = sp.symbols(
        "Ndot N1dot N2dot N3dot h11 h22 h33 h12 h13 h23", real=True
    )
    _, _, _, _, h11, h22, h33, h12, h13, h23 = velocities

    tr_h = h11 + h22 + h33
    hij_hij = h11**2 + h22**2 + h33**2 + 2 * (h12**2 + h13**2 + h23**2)
    lagrangian_kinetic = sp.expand(M2 / 8 * (hij_hij - tr_h**2))
    hessian = sp.hessian(lagrangian_kinetic, velocities)
    return hessian, hessian.rank(), hessian.nullspace()


def kessence_coefficients() -> dict[str, sp.Expr]:
    """Return the frozen-background phase kinetic/gradient coefficients."""
    P_Y, P_YY, Y = sp.symbols("P_Y P_YY Y", real=True)
    A = sp.simplify(P_Y + 2 * Y * P_YY)
    B = P_Y
    c2 = sp.simplify(B / A)
    return {"A": A, "B": B, "c_phase_squared": c2}


def principal_symbol(complex_components: int = 2) -> dict[str, Any]:
    """Construct the diagonal high-frequency symbol on a homogeneous branch.

    Metric scalar/vector variables are constraints in the GR baseline.  The
    displayed propagating variables are two TT tensors, the radial amplitude,
    the phase clock, and 2(N-1) projective internal real modes.
    """
    if complex_components < 1:
        raise ValueError("complex_components must be >= 1")

    omega, k = sp.symbols("omega k", real=True)
    A, B, Kz = sp.symbols("A B K_z", positive=True)

    labels = ["h_plus", "h_cross", "rho", "pi_clock"]
    entries: list[sp.Expr] = [
        omega**2 - k**2,
        omega**2 - k**2,
        omega**2 - k**2,
        A * omega**2 - B * k**2,
    ]

    internal_count = 2 * (complex_components - 1)
    for index in range(internal_count):
        labels.append(f"xi_{index + 1}")
        entries.append(Kz * (omega**2 - k**2))

    matrix = sp.diag(*entries)
    determinant = sp.factor(matrix.det())
    return {
        "labels": labels,
        "matrix": matrix,
        "determinant": determinant,
        "phase_speed_squared": sp.simplify(B / A),
        "internal_real_modes": internal_count,
    }


def flat_clock_no_go() -> dict[str, sp.Expr | str]:
    """Algebraic flat, stress-free clock condition for a P(Y,R) sector.

    For constant R and timelike Y>0:
      pressure = P,
      energy density = 2 Y P_Y - P.
    Requiring both to vanish forces P = 0 and P_Y = 0.  Consequently the
    two-derivative k^2 gradient coefficient of the clock perturbation vanishes.
    """
    Y, P, P_Y, P_YY = sp.symbols("Y P P_Y P_YY", real=True)
    pressure = P
    density = 2 * Y * P_Y - P
    solution = sp.solve([sp.Eq(pressure, 0), sp.Eq(density, 0)], [P, P_Y], dict=True)
    A_on_branch = sp.simplify((P_Y + 2 * Y * P_YY).subs(solution[0]))
    B_on_branch = sp.simplify(P_Y.subs(solution[0]))
    return {
        "pressure": pressure,
        "density": density,
        "solution": str(solution),
        "clock_time_coefficient_on_branch": A_on_branch,
        "clock_k2_coefficient_on_branch": B_on_branch,
    }


def build_from_theta(theta: np.ndarray, w: np.ndarray, n: float) -> tuple[np.ndarray, np.ndarray]:
    """Build g and the g-unit clock covector v from (Theta,w,n)."""
    theta_inv = np.linalg.inv(theta)
    x = float(w @ theta_inv @ w)
    if x <= 0 or n <= 0:
        raise ValueError("Regular branch requires positive-definite Theta, w != 0, n > 0")
    u = w / np.sqrt(x)
    g = theta - (1.0 + 1.0 / n**2) * np.outer(u, u)
    y = float(-w @ np.linalg.inv(g) @ w)
    if y <= 0:
        raise AssertionError("Constructed phase covector is not timelike in g")
    v = w / np.sqrt(y)
    return g, v


def reconstruct_theta(g: np.ndarray, v: np.ndarray, n: float) -> np.ndarray:
    return g + (n**2 + 1.0) * np.outer(v, v)


def disformal_invertibility_trials(trials: int = 500, seed: int = 20260626) -> dict[str, float | int]:
    rng = np.random.default_rng(seed)
    max_theta_error = 0.0
    max_unit_error = 0.0
    max_signature_error = 0

    for _ in range(trials):
        a = rng.normal(size=(4, 4))
        theta = a.T @ a + 0.25 * np.eye(4)
        w = rng.normal(size=4)
        while np.linalg.norm(w) < 1e-12:
            w = rng.normal(size=4)
        n = float(np.exp(rng.normal(scale=0.5)))

        g, v = build_from_theta(theta, w, n)
        theta_back = reconstruct_theta(g, v, n)
        max_theta_error = max(max_theta_error, float(np.max(np.abs(theta_back - theta))))
        max_unit_error = max(max_unit_error, float(abs(v @ np.linalg.inv(g) @ v + 1.0)))
        eigenvalues = np.linalg.eigvalsh(g)
        signature = (int(np.sum(eigenvalues < 0)), int(np.sum(eigenvalues > 0)))
        if signature != (1, 3):
            max_signature_error += 1

    return {
        "trials": trials,
        "max_theta_reconstruction_error": max_theta_error,
        "max_g_unit_clock_error": max_unit_error,
        "signature_failures": max_signature_error,
    }


def health_example() -> dict[str, float | bool]:
    """One non-fitted point illustrating the analytic inequalities."""
    Y = 1.0
    P_Y = 1.0
    P_YY = 0.25
    Kz = 1.0
    A = P_Y + 2 * Y * P_YY
    c2 = P_Y / A
    return {
        "Y": Y,
        "P_Y": P_Y,
        "P_YY": P_YY,
        "A": A,
        "K_z": Kz,
        "phase_speed_squared": c2,
        "no_ghost": A > 0 and Kz > 0,
        "no_gradient_instability": P_Y > 0,
        "subluminal_phase": 0 < c2 <= 1,
    }


def build_report(complex_components: int = 2) -> dict[str, Any]:
    hessian, rank, nullspace = adm_velocity_hessian()
    symbol = principal_symbol(complex_components)
    coefficients = kessence_coefficients()
    no_go = flat_clock_no_go()

    return {
        "constraint_count": asdict(parent_constraint_count(complex_components)),
        "adm_hessian": {
            "shape": list(hessian.shape),
            "rank": rank,
            "nullity": len(nullspace),
            "null_directions": [str(vector.T) for vector in nullspace],
            "matrix": str(hessian),
        },
        "matter_coefficients": {key: str(value) for key, value in coefficients.items()},
        "principal_symbol": {
            "labels": symbol["labels"],
            "internal_real_modes": symbol["internal_real_modes"],
            "matrix": str(symbol["matrix"]),
            "determinant": str(symbol["determinant"]),
            "phase_speed_squared": str(symbol["phase_speed_squared"]),
        },
        "flat_clock_no_go": {key: str(value) for key, value in no_go.items()},
        "disformal_invertibility": disformal_invertibility_trials(),
        "healthy_example": health_example(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components", type=int, default=2, help="Complex components N")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_core_symbolic_report.json",
        help="JSON report path",
    )
    args = parser.parse_args()

    report = build_report(args.components)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Theta–Psi core symbolic checks")
    print(f"  complex components N: {args.components}")
    print(f"  physical DOF in baseline: {report['constraint_count']['total_physical_dof']}")
    print(f"  ADM Hessian rank/nullity: {report['adm_hessian']['rank']}/{report['adm_hessian']['nullity']}")
    print(f"  principal modes: {', '.join(report['principal_symbol']['labels'])}")
    print(f"  disformal signature failures: {report['disformal_invertibility']['signature_failures']}")
    print(f"  report: {args.output}")


if __name__ == "__main__":
    main()
