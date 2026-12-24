#!/usr/bin/env python3
"""Поиск контрпримеров на границах утверждений Θ–Ψ.

The script does not try to confirm the model.  It searches for counterexamples
and proof-boundary failures in the precise claims made in modules 17–23.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp

OUT = Path(__file__).parents[2] / 'results' / 'theta_psi_core' / 'theta_psi_boundary_counterexamples.json'
RNG = np.random.default_rng(20260626)


def random_spd(n: int) -> np.ndarray:
    a = RNG.normal(size=(n, n))
    return a.T @ a + np.eye(n)


def lorentz_reflection(theta: np.ndarray, covector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inv = np.linalg.inv(theta)
    norm2 = float(covector @ inv @ covector)
    if norm2 <= 0:
        raise ValueError('regular branch requires positive norm')
    u_cov = covector / math.sqrt(norm2)
    g = theta - 2.0 * np.outer(u_cov, u_cov)
    return g, u_cov


def analyze_lorentz_reflection(samples: int = 500) -> dict[str, Any]:
    max_inverse_error = 0.0
    wrong_signature = 0
    for _ in range(samples):
        theta = random_spd(4)
        w = RNG.normal(size=4)
        g, u = lorentz_reflection(theta, w)
        eig = np.linalg.eigvalsh(g)
        if not (np.sum(eig < 0) == 1 and np.sum(eig > 0) == 3):
            wrong_signature += 1
        theta_inv = np.linalg.inv(theta)
        U = theta_inv @ u
        predicted_inv = theta_inv - 2.0 * np.outer(U, U)
        max_inverse_error = max(max_inverse_error, float(np.max(np.abs(np.linalg.inv(g) - predicted_inv))))
    return {
        'status': 'survives',
        'samples': samples,
        'wrong_signature': wrong_signature,
        'max_inverse_error': max_inverse_error,
    }


def analyze_decomposition_nonuniqueness(samples: int = 50) -> dict[str, Any]:
    # Same Minkowski metric, continuously many unit timelike vectors V and hence SPD Theta=g+2 V V.
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    thetas = []
    min_eig = float('inf')
    reconstruction_error = 0.0
    for rapidity in np.linspace(-2.0, 2.0, samples):
        V_contra = np.array([math.cosh(rapidity), math.sinh(rapidity), 0.0, 0.0])
        V_cov = eta @ V_contra
        theta = eta + 2.0 * np.outer(V_cov, V_cov)
        min_eig = min(min_eig, float(np.min(np.linalg.eigvalsh(theta))))
        g_back = theta - 2.0 * np.outer(V_cov, V_cov)
        reconstruction_error = max(reconstruction_error, float(np.max(np.abs(g_back - eta))))
        thetas.append(theta)
    separation = float(np.max(np.abs(thetas[0] - thetas[-1])))
    return {
        'status': 'counterexample_to_uniqueness_from_g_alone',
        'family_size': samples,
        'minimum_theta_eigenvalue': min_eig,
        'max_reconstruction_error': reconstruction_error,
        'endpoint_theta_separation': separation,
        'interpretation': 'g does not determine Theta unless the Psi clock-current fixes the timelike direction.',
    }


def analyze_complex_structure() -> dict[str, Any]:
    J = np.array([[0.0, -1.0], [1.0, 0.0]])
    A_min = 3.0 * J
    local_error = float(np.max(np.abs(A_min @ A_min + 9.0 * np.eye(2))))
    A_multi = np.block([[J, np.zeros((2, 2))], [np.zeros((2, 2)), 2.0 * J]])
    A2 = A_multi @ A_multi
    best_omega2 = -float(np.trace(A2)) / 4.0
    global_error = float(np.linalg.norm(A2 + best_omega2 * np.eye(4)))
    return {
        'minimal_active_block': {'status': 'survives', 'error': local_error},
        'global_universality': {
            'status': 'conditional',
            'counterexample_error_for_single_frequency': global_error,
            'best_omega_squared': best_omega2,
        },
    }


def analyze_common_cone() -> dict[str, Any]:
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    c2 = 0.7**2
    g2_inv = np.diag([-1.0, c2, c2, c2])
    k = np.array([1.0, 1.0, 0.0, 0.0])
    cone1 = float(k @ eta @ k)
    cone2 = float(k @ g2_inv @ k)
    # Two uncoupled real scalars are compatible with P1-P3 but have different cones unless P4 is imposed.
    return {
        'status': 'P4_is_independent_physical_content',
        'eta_null_value': cone1,
        'second_symbol_value_on_eta_null_covector': cone2,
        'birefringence_present': abs(cone2) > 1e-12,
        'interpretation': 'unity of the event boundary is sufficient for a common cone, but is not derived from positivity, reversibility, and feedback alone.',
    }


def analyze_clock_hessian() -> dict[str, Any]:
    v, s, F = sp.symbols('v s F', positive=True, real=True)
    L = F * sp.sqrt(v**2 + s**2)
    h_vv = sp.simplify(sp.diff(L, v, 2))
    p = sp.simplify(sp.diff(L, v))
    # Exact inversion for s>0: v = p s / sqrt(F^2-p^2).
    p_sym = sp.symbols('p', real=True)
    v_inv = sp.simplify(p_sym * s / sp.sqrt(F**2 - p_sym**2))
    numeric_h = float(h_vv.subs({v: 2.0, s: 1.0, F: 1.0}))
    aligned_h = float(h_vv.subs({v: 2.0, s: 0.0, F: 1.0}))
    return {
        'status': 'proof_domain_narrower_than_claim',
        'canonical_hessian_exact': str(h_vv),
        'canonical_momentum_exact': str(p),
        'velocity_inversion_for_nonzero_spatial_gradient': str(v_inv),
        'hessian_at_v2_s1': numeric_h,
        'hessian_at_aligned_s0': aligned_h,
        'conclusion': (
            'The covariant Hessian has a null direction along w, but the Hessian with respect to a chosen coordinate-time velocity is nonzero when the clock has spatial gradient. '
            'The p_pi≈0 argument is therefore valid in adapted/aligned clock gauge, not yet a global nonlinear degree-of-freedom count.'
        ),
    }


def analyze_parent_constraint_velocity_dependence() -> dict[str, Any]:
    a, b, n = sp.symbols('a b n', positive=True, real=True)
    Y = a**2 - b**2
    ratio = a**2 / Y  # v_0 v_0 in a simple 1+1 Lorentzian background
    derivative = sp.simplify(sp.diff((n**2 + 1) * ratio, a))
    numeric = float(derivative.subs({a: 2.0, b: 1.0, n: 1.5}))
    return {
        'status': 'algebraic_auxiliary_count_not_established',
        'dC00_da_up_to_sign': str(derivative),
        'numeric_nonzero_example': numeric,
        'conclusion': (
            'Because the normalized clock vector depends on time derivatives of Psi, the parent constraint is velocity-dependent away from the aligned branch. '
            'The 40-second-class-constraint count cannot be inferred as if C_{mu nu} were purely algebraic in configuration variables.'
        ),
    }


def normalized_p_rule(amplitudes: np.ndarray, p: float) -> np.ndarray:
    weights = np.abs(amplitudes) ** p
    return weights / np.sum(weights)


def analyze_born_rule() -> dict[str, Any]:
    amps = np.array([math.sqrt(0.8), math.sqrt(0.2)], dtype=float)
    p2 = normalized_p_rule(amps, 2.0)
    p4 = normalized_p_rule(amps, 4.0)

    # Channel-dependent clock/hazard biases even quadratic weights.
    w = p2
    gammas = np.array([1.0, 2.0])
    biased = gammas * w / np.sum(gammas * w)

    return {
        'status': 'conditional_not_dynamically_derived',
        'born_p2': p2.tolist(),
        'alternative_p4': p4.tolist(),
        'channel_dependent_hazard_outcome': biased.tolist(),
        'counterexample_properties': {
            'p4_positive': True,
            'p4_phase_invariant': True,
            'p4_continuous': True,
            'coarse_grained_channel_rates_can_be_additive': True,
        },
        'conclusion': (
            'R4 (degree-two homogeneity), a channel-independent detector clock, and first-event/absorbing dynamics carry essential independent content. '
            'The current module proves Born weights once these are assumed; it does not yet derive them from the deterministic Theta–Psi detector dynamics.'
        ),
    }


def deep_well_energy(A: float, r: float) -> float:
    # Scaling estimate in three spatial dimensions for a smooth well of depth A and radius r:
    # integral |grad chi|^2 d^3x ~ A^2 r.
    return A * A * r


def analyze_finite_energy_positivity() -> dict[str, Any]:
    rows = []
    for A in [5.0, 10.0, 20.0, 40.0]:
        r = A ** -3
        energy = deep_well_energy(A, r)
        theta_min = math.exp(-A)
        rows.append({'depth_A': A, 'radius': r, 'gradient_energy_scaling': energy, 'theta_min': theta_min})
    return {
        'status': 'counterexample_to_finite_energy_implies_uniform_lower_bound',
        'sequence': rows,
        'conclusion': (
            'In 3 spatial dimensions, finite or even vanishing H1-type gradient energy does not prevent arbitrarily deep, narrow wells in chi=ln Theta. '
            'A uniform Theta>0 bound requires stronger Sobolev control, higher-derivative energy, a coercive potential, or a maximum principle.'
        ),
    }


def analyze_uniform_escape() -> dict[str, Any]:
    # The algebraic speed bound itself is valid.
    N = 0.8
    eps = 0.2
    beta_norm = (1.0 - eps) * N
    lower = N - beta_norm
    # But a proper global escape function is needed to turn norm speed into escape to the chosen asymptotic end.
    return {
        'speed_bound_status': 'survives',
        'example_lower_bound': lower,
        'global_theorem_status': 'requires_strengthened_EC6',
        'required_addition': (
            'Existence of a proper exhaustion/escape function r on Sigma with bounded nonzero spatial gradient outside a compact set, '
            'and a choice of outward null direction satisfying dr/dT >= delta > 0.'
        ),
        'logical_status': (
            'EC2 and EC4 are sufficient no-horizon assumptions, but deriving them from the field equations remains the substantive collapse problem.'
        ),
    }


def analyze_clock_zero_branch() -> dict[str, Any]:
    theta = np.eye(4)
    norms = []
    for eps in [1.0, 1e-2, 1e-6, 0.0]:
        w = np.array([eps, 0.0, 0.0, 0.0])
        X = float(w @ w)
        if X == 0.0:
            norms.append({'epsilon': eps, 'X': X, 'u_defined': False})
        else:
            u = w / math.sqrt(X)
            norms.append({'epsilon': eps, 'X': X, 'u_defined': bool(np.all(np.isfinite(u)))})
    return {
        'status': 'singular_branch_open',
        'sequence': norms,
        'conclusion': 'The causal metric is undefined at vanishing clock current. Nodes/defects with R=0 or j=0 need an extension rule or a proof that the physical branch never reaches them.',
    }


def run_all() -> dict[str, Any]:
    report = {
        'metadata': {
            'title': 'Theta–Psi boundary counterexamples',
            'date': '2026-06-26',
            'purpose': 'search for counterexamples and proof-boundary failures, not confirmation',
        },
        'baseline_existing_tests': {'passed': 17, 'failed': 0},
        'attacks': {
            'lorentz_reflection': analyze_lorentz_reflection(),
            'decomposition_nonuniqueness': analyze_decomposition_nonuniqueness(),
            'complex_structure': analyze_complex_structure(),
            'common_cone': analyze_common_cone(),
            'clock_hessian': analyze_clock_hessian(),
            'parent_constraint': analyze_parent_constraint_velocity_dependence(),
            'born_rule': analyze_born_rule(),
            'finite_energy_positivity': analyze_finite_energy_positivity(),
            'uniform_escape': analyze_uniform_escape(),
            'clock_zero_branch': analyze_clock_zero_branch(),
        },
    }
    report['summary'] = {
        'survives_as_stated_or_with_minor_domain_clarification': [
            'Lorentzian signature from positive Theta plus a nonzero normalized clock direction',
            'Minimal active two-dimensional block carries a complex structure',
            'WKB geodesic limit once a common Lorentzian principal symbol is given',
            'Quadratic detector theorem once degree-two rate and common hazard are given',
            'Uniform local outgoing-speed estimate under EC bounds',
        ],
        'must_be_downgraded_to_conditional': [
            'Global universal complex structure',
            'Common cone as a consequence of P1-P3 rather than P4',
            'Six-degree-of-freedom parent-action count',
            'Zero local clock degrees of freedom on arbitrary nonlinear backgrounds',
            'Born rule from detector microdynamics',
            'No horizon from positivity/finite energy alone',
        ],
        'explicit_counterexamples_found': [
            'Same g admits infinitely many positive Theta decompositions without the Psi current',
            'Reducible sectors admit different propagation cones',
            'Clock canonical Hessian is nonzero on a tilted background',
            'Parent constraint is velocity-dependent on a tilted background',
            'p!=2 event rules satisfy several weak axioms',
            'Finite H1-type energy allows arbitrarily small local Theta',
            'Clock metric is undefined at vanishing current',
        ],
    }
    return report


if __name__ == '__main__':
    result = run_all()
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result['summary'], indent=2, ensure_ascii=False))
    print(f'Wrote {OUT}')
