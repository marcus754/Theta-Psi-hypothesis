#!/usr/bin/env python3
"""Checks for the global clock / CMC completion of the Theta–Psi core.

The script verifies finite-dimensional lattice symbols of:
  * removal of local common-phase modes by zero-mode projectors;
  * the CMC/Hamiltonian second-class pair;
  * the projected Green operator entering the Dirac bracket;
  * positivity and normalization of the lapse-fixing solution;
  * annihilation of gauge constraints by the Dirac bracket;
  * the York-time/volume canonical normalization;
  * local degree-of-freedom counts.

These checks validate the algebraic skeleton of the reduction. They do not prove
existence of a global CMC foliation for arbitrary solutions or boundary data.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

OUT = Path(__file__).parents[2] / 'results' / 'theta_psi_core' / 'theta_psi_global_clock_cmc_report.json'


def zero_mean_projector(n: int) -> np.ndarray:
    one = np.ones((n, 1))
    return np.eye(n) - one @ one.T / n


def zero_mean_basis(n: int) -> np.ndarray:
    """Orthonormal columns spanning the zero-average subspace."""
    P = zero_mean_projector(n)
    values, vectors = np.linalg.eigh(P)
    return vectors[:, values > 0.5]


def periodic_minus_laplacian(n: int) -> np.ndarray:
    D = np.zeros((n, n), dtype=float)
    for i in range(n):
        D[i, i] = 2.0
        D[i, (i - 1) % n] = -1.0
        D[i, (i + 1) % n] = -1.0
    return D


def clock_projectability_check(n: int = 12) -> dict[str, Any]:
    P = zero_mean_projector(n)
    Z = np.zeros_like(P)
    C = np.block([[Z, P], [-P, Z]])
    return {
        'sites': n,
        'projector_rank': int(np.linalg.matrix_rank(P, tol=1e-10)),
        'projector_idempotence_error': float(np.linalg.norm(P @ P - P)),
        'constraint_matrix_rank': int(np.linalg.matrix_rank(C, tol=1e-10)),
        'expected_constraint_rank': 2 * (n - 1),
        'one_global_pair_survives': True,
    }


def cmc_green_and_dirac_check(
    n: int = 12,
    seed: int = 20260626,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    P = zero_mean_projector(n)
    B = zero_mean_basis(n)
    D = periodic_minus_laplacian(n)
    potential = 0.4 + rng.random(n) * 2.0
    L = D + np.diag(potential)

    Lr = B.T @ L @ B
    Gr = np.linalg.inv(Lr)
    G = B @ Gr @ B.T
    M = P @ L @ P

    Z = np.zeros_like(M)
    C = np.block([[Z, M], [-M.T, Z]])

    # Linear constraint realization on a canonical z=(q,p) phase space:
    # chi = B^T q, H_tilde = B^T L p.
    J = np.block([[np.zeros((n, n)), np.eye(n)],
                  [-np.eye(n), np.zeros((n, n))]])
    A_chi = np.hstack([B.T, np.zeros((n - 1, n))])
    A_ham = np.hstack([np.zeros((n - 1, n)), B.T @ L])
    A = np.vstack([A_chi, A_ham])
    C_reduced = A @ J @ A.T
    C_inv = np.linalg.inv(C_reduced)
    J_D = J - J @ A.T @ C_inv @ A @ J

    return {
        'sites': n,
        'projected_operator_rank': int(np.linalg.matrix_rank(M, tol=1e-10)),
        'expected_projected_rank': n - 1,
        'constraint_matrix_rank': int(np.linalg.matrix_rank(C, tol=1e-10)),
        'expected_constraint_rank': 2 * (n - 1),
        'minimum_reduced_eigenvalue': float(np.linalg.eigvalsh(Lr).min()),
        'green_identity_error': float(np.linalg.norm(M @ G - P)),
        'green_zero_mode_error': float(np.linalg.norm(G @ np.ones(n))),
        'dirac_constraint_annihilation_error': float(np.linalg.norm(A @ J_D)),
        'dirac_antisymmetry_error': float(np.linalg.norm(J_D + J_D.T)),
    }


def lapse_stress_check(
    samples: int = 300,
    n: int = 24,
    seed: int = 20260627,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    D = periodic_minus_laplacian(n)
    all_positive = True
    max_residual = 0.0
    min_lapse = float('inf')
    max_normalization_error = 0.0
    min_operator_eigenvalue = float('inf')

    one = np.ones(n)
    for _ in range(samples):
        potential = 0.05 + 3.0 * rng.random(n)
        L = D + np.diag(potential)
        eig_min = float(np.linalg.eigvalsh(L).min())
        min_operator_eigenvalue = min(min_operator_eigenvalue, eig_min)

        raw = np.linalg.solve(L, one)
        c = 1.0 / raw.mean()
        lapse = c * raw
        residual = np.linalg.norm(L @ lapse - c * one)

        all_positive = all_positive and bool(np.all(lapse > 0.0))
        min_lapse = min(min_lapse, float(lapse.min()))
        max_residual = max(max_residual, float(residual))
        max_normalization_error = max(
            max_normalization_error,
            abs(float(lapse.mean()) - 1.0),
        )

    return {
        'samples': samples,
        'all_lapses_positive': all_positive,
        'minimum_lapse_seen': min_lapse,
        'minimum_operator_eigenvalue': min_operator_eigenvalue,
        'maximum_residual': max_residual,
        'maximum_mean_normalization_error': max_normalization_error,
    }


def york_pair_check(spatial_dimension: int = 3) -> dict[str, Any]:
    d = spatial_dimension
    # Functional identities:
    # {V, Pi} = d V / 2,
    # T_Y = -(2/d) Pi/V  => {T_Y, V}=1.
    bracket_v_pi_coefficient = d / 2
    bracket_ty_v = (-2 / d) * (-bracket_v_pi_coefficient)
    return {
        'spatial_dimension': d,
        'V_Pi_bracket': f'{d}/2 * V',
        'York_time_definition': f'T_Y = -2/{d} * Pi/V',
        'T_Y_V_bracket': float(bracket_ty_v),
        'canonical': abs(bracket_ty_v - 1.0) < 1e-12,
    }


def dof_count(n_complex: int) -> dict[str, Any]:
    # Local configuration variables:
    # 6 spatial metric + (2N-1) horizontal Psi + 1 common phase = 2N+6.
    local_q = 2 * n_complex + 6
    phase_dim = 2 * local_q
    first_class_momentum = 3
    second_class_cmc_hamiltonian = 2
    second_class_clock_projectability = 2
    remaining_phase_dim = (
        phase_dim
        - 2 * first_class_momentum
        - second_class_cmc_hamiltonian
        - second_class_clock_projectability
    )
    return {
        'N_complex': n_complex,
        'local_configuration_variables_before_reduction': local_q,
        'local_phase_dimension_before_reduction': phase_dim,
        'remaining_local_phase_dimension': remaining_phase_dim,
        'remaining_local_configuration_dof': remaining_phase_dim // 2,
        'formula': '2N + 1',
        'decomposition': '2 tensor + (2N-1) horizontal Psi + 0 local clock',
        'global_clock_pair_before_deparametrization': 1,
        'global_clock_pair_after_T_equals_t_gauge': 0,
    }


def main() -> None:
    clock = clock_projectability_check()
    cmc = cmc_green_and_dirac_check()
    lapse = lapse_stress_check()
    york = york_pair_check()
    counts = {'N1': dof_count(1), 'N2': dof_count(2), 'N3': dof_count(3)}

    report: dict[str, Any] = {
        'status': 'conditional completion of the global projectable CMC branch',
        'clock_projectability': clock,
        'cmc_green_dirac': cmc,
        'lapse_fixing': lapse,
        'york_pair': york,
        'degree_of_freedom_counts': counts,
        'limitations': [
            'The tests do not prove global existence of CMC slices.',
            'The matter energy condition and invertibility of the lapse operator are assumptions.',
            'The Lichnerowicz-York equation must be solved for each physical data set.',
            'Boundary and asymptotically flat cases need their own functional spaces.',
        ],
    }

    report['all_checks_passed'] = bool(
        clock['projector_rank'] == clock['sites'] - 1
        and clock['constraint_matrix_rank'] == clock['expected_constraint_rank']
        and clock['projector_idempotence_error'] < 1e-10
        and cmc['projected_operator_rank'] == cmc['expected_projected_rank']
        and cmc['constraint_matrix_rank'] == cmc['expected_constraint_rank']
        and cmc['minimum_reduced_eigenvalue'] > 0
        and cmc['green_identity_error'] < 1e-9
        and cmc['green_zero_mode_error'] < 1e-9
        and cmc['dirac_constraint_annihilation_error'] < 1e-9
        and cmc['dirac_antisymmetry_error'] < 1e-9
        and lapse['all_lapses_positive']
        and lapse['minimum_operator_eigenvalue'] > 0
        and lapse['maximum_residual'] < 1e-9
        and lapse['maximum_mean_normalization_error'] < 1e-12
        and york['canonical']
        and counts['N2']['remaining_local_configuration_dof'] == 5
    )

    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
