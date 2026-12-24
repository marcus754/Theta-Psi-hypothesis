#!/usr/bin/env python3
"""Спектральная проверка сглаженной алгебры на периодическом фоне.

Спектральная производная используется как согласованный оператор переноса
для гладких периодических профилей. Это исправительный эксперимент после
найденного дефекта центральной разности. Результат относится только к
периодической Fourier-дискретизации.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def spectral_gradient(field: np.ndarray, length: float = 2.0 * np.pi) -> np.ndarray:
    n = field.size
    wave_numbers = 2.0 * np.pi * np.fft.fftfreq(n, d=length / n)
    return np.fft.ifft(1j * wave_numbers * np.fft.fft(field)).real


def potential(r: np.ndarray, s: np.ndarray) -> np.ndarray:
    return (r * r - 1.0) ** 2 + 0.5 * s * s + 0.2 * r * s


def state(sites: int) -> np.ndarray:
    x = 2.0 * np.pi * np.arange(sites) / sites
    a = np.full(sites, 1.4)
    r = 0.3 + 0.2 * np.sin(x)
    s = 0.15 * np.cos(2.0 * x)
    gr, gs = spectral_gradient(r), spectral_gradient(s)
    energy = a**3 * potential(r, s) + 0.5 * a**3 * (gr * gr + gs * gs)
    pa = np.sqrt(24.0 * a * energy)
    return np.concatenate([np.column_stack([a, r, s]).ravel(), np.column_stack([pa, np.zeros(sites), np.zeros(sites)]).ravel()])


def densities(z: np.ndarray, sites: int) -> tuple[np.ndarray, np.ndarray]:
    fields = z[: 3 * sites].reshape(sites, 3)
    momenta = z[3 * sites:].reshape(sites, 3)
    a, r, s = fields.T
    pa, pr, ps = momenta.T
    ga, gr, gs = spectral_gradient(a), spectral_gradient(r), spectral_gradient(s)
    h = -pa * pa / (24.0 * a) + pr * pr / (2.0 * a**3) + ps * ps / (2.0 * a**3) + a**3 * potential(r, s) + 0.5 * a**3 * (ga * ga + gr * gr + gs * gs)
    d = pa * ga + pr * gr + ps * gs
    return h, d


def _gradient(function, z: np.ndarray, step: float = 1e-6) -> np.ndarray:
    out = np.zeros(z.size)
    for i in range(z.size):
        plus = z.copy(); minus = z.copy()
        plus[i] += step; minus[i] -= step
        out[i] = (function(plus) - function(minus)) / (2.0 * step)
    return out


def analyze(sites: int) -> dict[str, Any]:
    z = state(sites)
    dx = 2.0 * np.pi / sites
    x = 2.0 * np.pi * np.arange(sites) / sites
    lapse = 1.0 + 0.2 * np.cos(x)
    lapse_2 = 0.8 + 0.15 * np.sin(2.0 * x)
    shift = 0.3 * np.sin(x)
    dim = 3 * sites
    poisson = np.zeros((2 * dim, 2 * dim))
    poisson[:dim, dim:] = np.eye(dim)
    poisson[dim:, :dim] = -np.eye(dim)

    def H(smear):
        return lambda y: float(np.dot(smear, densities(y, sites)[0]) * dx)

    def D(smear):
        return lambda y: float(np.dot(smear, densities(y, sites)[1]) * dx)

    bracket = lambda f, g: float(_gradient(f, z) @ poisson @ _gradient(g, z))
    actual = np.array([bracket(D(shift), D(lapse_2)), bracket(D(shift), H(lapse)), bracket(H(lapse), H(lapse_2))])
    expected = np.array([
        float(np.dot(shift * spectral_gradient(lapse_2) - lapse_2 * spectral_gradient(shift), densities(z, sites)[1]) * dx),
        float(np.dot(shift * spectral_gradient(lapse), densities(z, sites)[0]) * dx),
        float(np.dot(lapse * spectral_gradient(lapse_2) - lapse_2 * spectral_gradient(lapse), densities(z, sites)[1]) * dx),
    ])
    residual = np.max(np.abs(np.asarray(densities(z, sites))))
    return {
        "sites": sites,
        "constraint_residual": float(residual),
        "actual_brackets": actual.tolist(),
        "expected_brackets": expected.tolist(),
        "max_defect": float(np.max(np.abs(actual - expected))),
        "mixed_bracket_defect": float(abs(actual[1] - expected[1])),
        "status": "spectral_algebra_diagnostic",
        "limitations": [
            "периодические гладкие профили",
            "нелинейные произведения не проходят отдельную 2/3-dealiasing процедуру",
            "результат не заменяет аналитический непрерывный вывод",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "результаты" / "theta_psi_spectral_smeared_algebra_report.json")
    args = parser.parse_args()
    report = {str(n): analyze(n) for n in (8, 16, 32, 64)}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
