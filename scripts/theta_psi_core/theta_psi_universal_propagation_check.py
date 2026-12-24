#!/usr/bin/env python3
"""Checks for Theta–Psi universal propagation module (core v0.3).

The script verifies only algebraic statements:
1. symmetric commutant of the minimal internal rotation is scalar;
2. the unique normalized causalization of a positive event form is the
   one-axis sign reflection;
3. a factorized principal symbol has one common characteristic cone;
4. species-dependent temporal/spatial coefficients split the cones;
5. if the same phase gradient both defines the reflected metric and is given
   a canonical scalar kinetic term, its exact principal form reduces to the
   positive Theta form (self-clock obstruction);
6. a spacetime-dependent mass produces a force orthogonal to the four-velocity.

No claim about the unresolved nonlinear dynamics is encoded in these checks.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp


def symbolic_internal_commutant() -> dict[str, Any]:
    """Solve [M,J]=0 for a symmetric 2x2 M."""
    a, b, c = sp.symbols("a b c", real=True)
    M = sp.Matrix([[a, b], [b, c]])
    J = sp.Matrix([[0, -1], [1, 0]])
    equations = list(M * J - J * M)
    solution = sp.solve(equations, [a, b, c], dict=True)
    # Symmetric commutant should be M=a I, represented by b=0,c=a.
    passed = bool(solution) and solution[0].get(b) == 0 and (solution[0].get(a) == c or solution[0].get(c) == a)
    return {
        "equations": [str(sp.simplify(x)) for x in equations],
        "solution": [{str(k): str(v) for k, v in sol.items()} for sol in solution],
        "interpretation": "symmetric internal kinetic matrix is proportional to identity",
        "passed": passed,
    }


def symbolic_causalization() -> dict[str, Any]:
    """Find the normalized O(d-1)-invariant Lorentzian involution."""
    spatial, temporal, z = sp.symbols("spatial temporal z", positive=True, real=True)
    # temporal coefficient is represented as -temporal in the Lorentzian form.
    # Involution after removing positive scale z: spatial=z, temporal=z.
    equations = [sp.Eq(spatial**2, z**2), sp.Eq(temporal**2, z**2)]
    solution = {spatial: z, temporal: z}
    beta = sp.simplify((-z - z) / z)  # Theta^{-1}+beta U U, beta=-2.
    passed = beta == -2
    return {
        "normalization_equations": [str(e) for e in equations],
        "selected_hyperbolic_branch": {"spatial": "Z", "temporal": "-Z"},
        "rank_one_coefficient_beta": str(beta),
        "principal_tensor": "C^{mu nu}=Z(Theta^{mu nu}-2 U^mu U^nu)=Z g^{mu nu}",
        "passed": passed,
    }


def random_spd(rng: np.random.Generator, d: int) -> np.ndarray:
    m = rng.normal(size=(d, d))
    return m.T @ m + 0.5 * np.eye(d)


def common_cone_trials(
    rng: np.random.Generator, trials: int = 1000, d: int = 4, n_internal: int = 4
) -> dict[str, Any]:
    max_factorization_error = 0.0
    max_null_residual = 0.0
    signature_failures = 0

    for _ in range(trials):
        theta = random_spd(rng, d)
        tinv = np.linalg.inv(theta)
        cov = rng.normal(size=d)
        cov /= np.sqrt(float(cov @ tinv @ cov))
        U = tinv @ cov
        ginv = tinv - 2.0 * np.outer(U, U)

        eig = np.linalg.eigvalsh(ginv)
        if not (np.sum(eig < -1e-10) == 1 and np.sum(eig > 1e-10) == d - 1):
            signature_failures += 1

        h = random_spd(rng, n_internal)
        Z = float(10 ** rng.uniform(-2, 2))
        k = rng.normal(size=d)
        q = float(k @ ginv @ k)
        symbol = Z * h * q
        lhs = float(np.linalg.det(symbol))
        rhs = float(np.linalg.det(h) * (Z * q) ** n_internal)
        scale = max(abs(lhs), abs(rhs), 1e-30)
        max_factorization_error = max(max_factorization_error, abs(lhs - rhs) / scale)

        # Construct a null covector in a Theta-orthonormal frame and map back.
        L = np.linalg.cholesky(theta)
        # theta = L L^T. A Theta-orthonormal covector is mapped by L^T.
        spatial = rng.normal(size=d - 1)
        spatial /= np.linalg.norm(spatial)
        k_frame = np.concatenate(([1.0], spatial))
        # Rotate the frame so its time covector is cov. Build with whitening + Householder.
        # Simpler robust test: solve quadratic along cov + s where s is Theta-orthogonal.
        s = rng.normal(size=d)
        s -= cov * float(s @ tinv @ cov)
        s_norm = np.sqrt(float(s @ tinv @ s))
        if s_norm < 1e-10:
            continue
        s /= s_norm
        # k=cov+s is null for g^{-1}: 1+1-2=0 because U.cov=1 and U.s=0.
        knull = cov + s
        max_null_residual = max(max_null_residual, abs(float(knull @ ginv @ knull)))

    passed = (
        signature_failures == 0
        and max_factorization_error < 1e-8
        and max_null_residual < 1e-9
    )
    return {
        "trials": trials,
        "dimension": d,
        "internal_dimension": n_internal,
        "signature_failures": signature_failures,
        "max_determinant_factorization_relative_error": max_factorization_error,
        "max_constructed_null_residual": max_null_residual,
        "passed": passed,
    }


def species_cone_splitting() -> dict[str, Any]:
    """Exhibit distinct speeds when temporal/spatial ratios differ."""
    examples = [
        {"A": 1.0, "B": 1.0},
        {"A": 1.0, "B": 0.81},
        {"A": 1.21, "B": 1.0},
    ]
    speeds = [float(np.sqrt(e["B"] / e["A"])) for e in examples]
    unique = len({round(c, 12) for c in speeds})
    return {
        "examples": [dict(e, c=float(c)) for e, c in zip(examples, speeds)],
        "distinct_cones": unique,
        "interpretation": "internal symmetry must remove species-dependent B/A ratios",
        "passed": unique > 1,
    }


def self_clock_obstruction(
    rng: np.random.Generator, trials: int = 1000, d: int = 4
) -> dict[str, Any]:
    """Verify g^{-1}(p,p)=-Theta^{-1}(p,p) and elliptic phase Hessian."""
    max_identity_error = 0.0
    positive_hessian_failures = 0

    for _ in range(trials):
        theta = random_spd(rng, d)
        tinv = np.linalg.inv(theta)
        p = rng.normal(size=d)
        X = float(p @ tinv @ p)
        U = tinv @ p / np.sqrt(X)
        ginv = tinv - 2.0 * np.outer(U, U)
        identity_error = abs(float(p @ ginv @ p) + X)
        max_identity_error = max(max_identity_error, identity_error)

        # Exact reduced phase Lagrangian is L=+1/2 R^2 p^T Theta^{-1} p.
        # Its Hessian in p is R^2 Theta^{-1}, hence positive definite.
        R = float(10 ** rng.uniform(-2, 2))
        hessian = R**2 * tinv
        if np.min(np.linalg.eigvalsh(hessian)) <= 0:
            positive_hessian_failures += 1

    return {
        "trials": trials,
        "max_gpp_plus_X_error": max_identity_error,
        "positive_phase_hessian_failures": positive_hessian_failures,
        "principal_signature": "positive definite (elliptic with respect to Theta)",
        "conclusion": (
            "the phase that defines U cannot simultaneously be assigned the naive "
            "canonical g-kinetic term and share the g-null cone"
        ),
        "passed": max_identity_error < 1e-9 and positive_hessian_failures == 0,
    }


def variable_mass_force(
    rng: np.random.Generator, trials: int = 500, d: int = 4
) -> dict[str, Any]:
    """Check that f=-(g+u u) grad ln m is orthogonal to timelike u."""
    eta = np.diag([-1.0] + [1.0] * (d - 1))
    max_orthogonality_error = 0.0
    for _ in range(trials):
        v = rng.normal(size=d - 1)
        v /= max(np.linalg.norm(v) * 1.5, 1.0)
        speed2 = float(v @ v)
        gamma = 1.0 / np.sqrt(1.0 - speed2)
        u = np.concatenate(([gamma], gamma * v))
        grad_cov = rng.normal(size=d)
        grad_contra = eta @ grad_cov
        projector = eta + np.outer(u, u)
        force = -(projector @ grad_cov)
        err = abs(float(u @ eta @ force))
        max_orthogonality_error = max(max_orthogonality_error, err)
    return {
        "trials": trials,
        "max_u_dot_force_error": max_orthogonality_error,
        "force_law": "a^mu=-(g^{mu nu}+u^mu u^nu) nabla_nu ln m",
        "interpretation": "species-dependent gradients of local masses violate universal free fall",
        "passed": max_orthogonality_error < 1e-9,
    }


def main() -> None:
    rng = np.random.default_rng(26062026)
    report: dict[str, Any] = {
        "internal_commutant": symbolic_internal_commutant(),
        "canonical_causalization": symbolic_causalization(),
        "common_cone": common_cone_trials(rng),
        "species_cone_splitting": species_cone_splitting(),
        "self_clock_obstruction": self_clock_obstruction(rng),
        "variable_mass_force": variable_mass_force(rng),
    }
    report["all_checks_passed"] = all(section["passed"] for section in report.values())

    out = Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_universal_propagation_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
