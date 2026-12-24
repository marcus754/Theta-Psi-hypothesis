#!/usr/bin/env python3
"""Symbolic checks for the full first-order Dirac–Bergmann completion.

This module checks the finite-dimensional/Fourier symbol of the auxiliary
constraint matrices. It does not replace the functional-analytic treatment of
boundary conditions, but it proves the local rank statements used in
25_full_dirac_bergmann_analysis.md.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp

OUT = Path(__file__).parents[2] / 'results' / 'theta_psi_core' / 'theta_psi_full_dirac_report.json'


def theta_lambda_matrix() -> sp.Matrix:
    """Poisson matrix for (p_Theta, p_lambda, C, lambda), 10 components each."""
    I = sp.eye(10)
    Z = sp.zeros(10)
    # Ordering: pTheta, pLambda, C, Lambda
    return sp.Matrix.vstack(
        sp.Matrix.hstack(Z, Z, -I, Z),
        sp.Matrix.hstack(Z, Z, Z, -I),
        sp.Matrix.hstack(I, Z, Z, Z),
        sp.Matrix.hstack(Z, I, Z, Z),
    )


def clock_constraint_matrix() -> tuple[sp.Matrix, sp.Symbol]:
    """Fourier-symbol Poisson matrix for the first-order clock completion.

    Ordering:
      p_w(mu=0..3), p_B(mu=0..3), chi,
      D_i(i=1..3), E_mu(mu=0..3).

    M_{mu nu} is the algebraic Hessian d^2 U / dw_mu dw_nu.
    """
    d, s = 4, 3
    size = 16
    mat = sp.zeros(size)
    m = sp.Matrix(d, d, lambda i, j: sp.symbols(f'm{i}{j}'))
    for i in range(d):
        for j in range(i):
            m[i, j] = m[j, i]
    k = sp.symbols('k1:4')

    # {p_w_mu, D_i} = -delta_mu^i
    for mu in range(d):
        for i in range(s):
            value = -1 if mu == i + 1 else 0
            mat[mu, 9 + i] = value
            mat[9 + i, mu] = -value

    # {p_w_mu, E_nu} = -M_{nu mu}
    for mu in range(d):
        for nu in range(d):
            value = -m[nu, mu]
            mat[mu, 12 + nu] = value
            mat[12 + nu, mu] = -value

    # {p_B_mu, E_nu} = -delta_mu_nu
    for mu in range(d):
        for nu in range(d):
            value = -1 if mu == nu else 0
            mat[4 + mu, 12 + nu] = value
            mat[12 + nu, 4 + mu] = -value

    # {p_B_0, chi} = -1
    mat[4, 8] = -1
    mat[8, 4] = 1

    # {chi, D_i} = i k_i. The irrelevant factor i is suppressed.
    for i in range(s):
        mat[8, 9 + i] = k[i]
        mat[9 + i, 8] = -k[i]

    return mat, m[0, 0]


def degree_one_legendre() -> dict[str, Any]:
    """Legendre-map check for L=rho*sqrt(v^2+s^2)."""
    rho, v, s = sp.symbols('rho v s', positive=True, real=True)
    lag = rho * sp.sqrt(v**2 + s**2)
    momentum = sp.simplify(sp.diff(lag, v))
    hessian = sp.simplify(sp.diff(momentum, v))
    return {
        'lagrangian': str(lag),
        'momentum': str(momentum),
        'velocity_hessian': str(hessian),
        'regular_if_spatial_gradient_nonzero': bool(
            sp.simplify(hessian.subs({rho: 2, v: 3, s: 4})) != 0
        ),
        'singular_on_adapted_branch': bool(sp.simplify(hessian.subs(s, 0)) == 0),
    }


def dof_count(n_complex: int) -> int:
    # q = g(10)+Theta(10)+lambda(10)+w(4)+B(4)+phi(1)+remaining Psi(2N-1)
    q = 38 + 2 * n_complex
    phase_dim = 2 * q
    first_class = 8
    second_class = 40 + 16
    numerator = phase_dim - 2 * first_class - second_class
    if numerator % 2:
        raise RuntimeError('Non-integral degree-of-freedom count')
    return numerator // 2


def randomized_rank_checks(samples: int = 250, seed: int = 20260626) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    regular_ok = 0
    singular_ok = 0
    for _ in range(samples):
        # Build the same 16x16 matrix numerically.
        M = rng.normal(size=(4, 4))
        M = (M + M.T) / 2
        k = rng.normal(size=3)

        def build(h: np.ndarray) -> np.ndarray:
            A = np.zeros((16, 16), dtype=float)
            for mu in range(4):
                for i in range(3):
                    value = -1.0 if mu == i + 1 else 0.0
                    A[mu, 9 + i] = value
                    A[9 + i, mu] = -value
            for mu in range(4):
                for nu in range(4):
                    value = -h[nu, mu]
                    A[mu, 12 + nu] = value
                    A[12 + nu, mu] = -value
                    value2 = -1.0 if mu == nu else 0.0
                    A[4 + mu, 12 + nu] = value2
                    A[12 + nu, 4 + mu] = -value2
            A[4, 8] = -1.0
            A[8, 4] = 1.0
            for i in range(3):
                A[8, 9 + i] = k[i]
                A[9 + i, 8] = -k[i]
            return A

        if abs(M[0, 0]) < 0.2:
            M[0, 0] += np.sign(M[0, 0]) * 0.5 if M[0, 0] != 0 else 0.7
        regular_ok += int(np.linalg.matrix_rank(build(M), tol=1e-9) == 16)

        M_sing = M.copy()
        M_sing[0, 0] = 0.0
        singular_ok += int(np.linalg.matrix_rank(build(M_sing), tol=1e-9) == 14)

    return {
        'samples': samples,
        'regular_rank_16': regular_ok,
        'singular_rank_14': singular_ok,
        'all_regular_passed': regular_ok == samples,
        'all_singular_passed': singular_ok == samples,
    }


def main() -> None:
    tl = theta_lambda_matrix()
    clock, normal_curvature = clock_constraint_matrix()
    det_clock = sp.factor(clock.det())

    report: dict[str, Any] = {
        'theta_lambda': {
            'shape': list(tl.shape),
            'rank': int(tl.rank()),
            'determinant': str(sp.factor(tl.det())),
        },
        'clock_auxiliary': {
            'shape': list(clock.shape),
            'determinant': str(det_clock),
            'normal_legendre_curvature': str(normal_curvature),
            'regular_rank': int(clock.subs(normal_curvature, 2).rank()),
            'singular_rank_generic': int(clock.subs(normal_curvature, 0).rank()),
        },
        'degree_one_legendre': degree_one_legendre(),
        'dof_counts': {
            'N1': dof_count(1),
            'N2': dof_count(2),
            'formula': '2 + 2N',
        },
        'randomized': randomized_rank_checks(),
    }
    report['all_checks_passed'] = bool(
        report['theta_lambda']['rank'] == 40
        and report['clock_auxiliary']['regular_rank'] == 16
        and report['clock_auxiliary']['singular_rank_generic'] == 14
        and report['degree_one_legendre']['regular_if_spatial_gradient_nonzero']
        and report['degree_one_legendre']['singular_on_adapted_branch']
        and report['randomized']['all_regular_passed']
        and report['randomized']['all_singular_passed']
    )
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
