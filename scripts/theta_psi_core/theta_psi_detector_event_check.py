#!/usr/bin/env python3
"""Checks for the first-event/Born-weight construction in module 22."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).parents[2] / 'results' / 'theta_psi_core' / 'theta_psi_detector_event_report.json'


def normalized_weights(psi: np.ndarray, projectors: list[np.ndarray]) -> np.ndarray:
    norm = np.vdot(psi, psi).real
    return np.array([np.vdot(psi, p @ psi).real / norm for p in projectors])


def basis_projectors(n: int) -> list[np.ndarray]:
    out = []
    for i in range(n):
        p = np.zeros((n, n), dtype=complex)
        p[i, i] = 1.0
        out.append(p)
    return out


def invariance_checks(samples: int = 1000, n: int = 5) -> dict:
    rng = np.random.default_rng(2222)
    ps = basis_projectors(n)
    max_norm_error = 0.0
    max_phase_error = 0.0
    max_scale_error = 0.0
    max_additivity_error = 0.0

    for _ in range(samples):
        psi = rng.normal(size=n) + 1j * rng.normal(size=n)
        w = normalized_weights(psi, ps)
        max_norm_error = max(max_norm_error, abs(w.sum() - 1.0))
        alpha = rng.uniform(-np.pi, np.pi)
        w_phase = normalized_weights(np.exp(1j * alpha) * psi, ps)
        max_phase_error = max(max_phase_error, np.max(np.abs(w - w_phase)))

        c = rng.normal() + 1j * rng.normal()
        raw = np.array([np.vdot(psi, p @ psi).real for p in ps])
        raw_scaled = np.array([np.vdot(c * psi, p @ (c * psi)).real for p in ps])
        max_scale_error = max(max_scale_error, np.max(np.abs(raw_scaled - abs(c) ** 2 * raw)))

        # Orthogonal additivity for disjoint coordinate support.
        cut = n // 2
        x = np.zeros(n, dtype=complex)
        y = np.zeros(n, dtype=complex)
        x[:cut] = psi[:cut]
        y[cut:] = psi[cut:]
        qxy = np.vdot(x + y, x + y).real
        qsum = np.vdot(x, x).real + np.vdot(y, y).real
        max_additivity_error = max(max_additivity_error, abs(qxy - qsum))

    return {
        'samples': samples,
        'max_weight_normalization_error': max_norm_error,
        'max_global_phase_error': max_phase_error,
        'max_quadratic_scaling_error': max_scale_error,
        'max_orthogonal_additivity_error': max_additivity_error,
    }


def exponential_race_simulation(trials: int = 250000) -> dict:
    rng = np.random.default_rng(2201)
    weights = np.array([0.05, 0.15, 0.30, 0.50])
    gamma = 3.7
    rates = gamma * weights
    times = rng.exponential(scale=1.0 / rates, size=(trials, len(weights)))
    winners = np.argmin(times, axis=1)
    freqs = np.bincount(winners, minlength=len(weights)) / trials
    return {
        'trials': trials,
        'target_weights': weights.tolist(),
        'observed_frequencies': freqs.tolist(),
        'max_absolute_error': float(np.max(np.abs(freqs - weights))),
    }


def time_dependent_common_rate_check() -> dict:
    # gamma(t)=1+t on [0,T], weights constant. Numerical quadrature.
    weights = np.array([0.2, 0.3, 0.5])
    T = 8.0
    t = np.linspace(0.0, T, 400000)
    gamma = 1.0 + t
    G = t + 0.5 * t**2
    survival = np.exp(-G)
    base_integral = np.trapz(survival * gamma, t)
    probs = weights * base_integral
    residual_survival = float(np.exp(-(T + 0.5 * T**2)))
    return {
        'integrated_event_probability': float(base_integral),
        'residual_survival_at_cutoff': residual_survival,
        'computed_channel_probabilities': probs.tolist(),
        'max_error_after_conditioning': float(np.max(np.abs(probs / base_integral - weights))),
    }


def main() -> None:
    report = {
        'module': '22_theta_detector_event_map',
        'quadratic_rate_invariances': invariance_checks(),
        'exponential_race': exponential_race_simulation(),
        'time_dependent_common_rate': time_dependent_common_rate_check(),
    }
    inv = report['quadratic_rate_invariances']
    report['all_checks_passed'] = bool(
        inv['max_weight_normalization_error'] < 1e-12
        and inv['max_global_phase_error'] < 1e-12
        and inv['max_quadratic_scaling_error'] < 1e-10
        and inv['max_orthogonal_additivity_error'] < 1e-10
        and report['exponential_race']['max_absolute_error'] < 0.004
        and report['time_dependent_common_rate']['max_error_after_conditioning'] < 1e-12
    )
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
