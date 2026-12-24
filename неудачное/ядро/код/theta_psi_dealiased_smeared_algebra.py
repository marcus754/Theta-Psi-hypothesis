#!/usr/bin/env python3
"""Fourier-проверка алгебры с правилом 3/2 для нелинейных произведений."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _gradient(field: np.ndarray, length: float = 2.0 * np.pi) -> np.ndarray:
    n = field.size
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=length / n)
    return np.fft.ifft(1j * k * np.fft.fft(field)).real


def _upsample(field: np.ndarray, target: int) -> np.ndarray:
    n = field.size
    coeff = np.fft.fft(field) / n
    shifted = np.fft.fftshift(coeff)
    pad = target - n
    left, right = pad // 2, pad - pad // 2
    return np.fft.ifft(np.fft.ifftshift(np.pad(shifted, (left, right))) * target).real


def _downsample(field: np.ndarray, target: int) -> np.ndarray:
    source = field.size
    shifted = np.fft.fftshift(np.fft.fft(field) / source)
    cut = (source - target) // 2
    kept = shifted[cut:cut + target]
    return np.fft.ifft(np.fft.ifftshift(kept) * target).real


def _base_state(n: int) -> np.ndarray:
    x = 2.0 * np.pi * np.arange(n) / n
    a = np.full(n, 1.4)
    r = 0.3 + 0.2 * np.sin(x)
    s = 0.15 * np.cos(2.0 * x)
    m = 3 * n // 2
    rr, ss = _upsample(r, m), _upsample(s, m)
    gr, gs = _gradient(rr), _gradient(ss)
    v = (rr * rr - 1.0) ** 2 + 0.5 * ss * ss + 0.2 * rr * ss
    pa_high = np.sqrt(24.0 * 1.4 * (1.4**3 * v + 0.5 * 1.4**3 * (gr * gr + gs * gs)))
    # pa_high содержит низкие моды, поэтому возвращаем их на базовую сетку
    # спектральным усечением.
    pa = _downsample(pa_high, n)
    return np.concatenate([np.column_stack([a, r, s]).ravel(), np.column_stack([pa, np.zeros(n), np.zeros(n)]).ravel()])


def _densities(z: np.ndarray, n: int, target: int) -> tuple[np.ndarray, np.ndarray]:
    f = z[:3 * n].reshape(n, 3)
    p = z[3 * n:].reshape(n, 3)
    a, r, s = (_upsample(f[:, i], target) for i in range(3))
    pa, pr, ps = (_upsample(p[:, i], target) for i in range(3))
    ga, gr, gs = _gradient(a), _gradient(r), _gradient(s)
    v = (r * r - 1.0) ** 2 + 0.5 * s * s + 0.2 * r * s
    h = -pa * pa / (24.0 * a) + pr * pr / (2.0 * a**3) + ps * ps / (2.0 * a**3) + a**3 * v + 0.5 * a**3 * (ga * ga + gr * gr + gs * gs)
    d = pa * ga + pr * gr + ps * gs
    return h, d


def _numeric_gradient(function, z: np.ndarray) -> np.ndarray:
    out = np.zeros(z.size)
    for i in range(z.size):
        plus, minus = z.copy(), z.copy()
        plus[i] += 1e-6; minus[i] -= 1e-6
        out[i] = (function(plus) - function(minus)) / 2e-6
    return out


def analyze(n: int) -> dict[str, Any]:
    z = _base_state(n)
    target = 3 * n // 2
    x = 2.0 * np.pi * np.arange(target) / target
    dx = 2.0 * np.pi / target
    lapse = 1.0 + 0.2 * np.cos(x)
    shift = 0.3 * np.sin(x)
    lapse2 = 0.8 + 0.15 * np.sin(2 * x)
    dim = 3 * n
    J = np.zeros((2 * dim, 2 * dim)); J[:dim, dim:] = np.eye(dim); J[dim:, :dim] = -np.eye(dim)
    H = lambda sm: lambda y: float(np.dot(sm, _densities(y, n, target)[0]) * dx)
    D = lambda sm: lambda y: float(np.dot(sm, _densities(y, n, target)[1]) * dx)
    bracket = lambda f, g: float(_numeric_gradient(f, z) @ J @ _numeric_gradient(g, z))
    actual = np.array([bracket(D(shift), D(lapse2)), bracket(D(shift), H(lapse)), bracket(H(lapse), H(lapse2))])
    h0, d0 = _densities(z, n, target)
    grad = _gradient
    expected = np.array([
        np.dot(shift * grad(lapse2) - lapse2 * grad(shift), d0) * dx,
        np.dot(shift * grad(lapse), h0) * dx,
        np.dot(lapse * grad(lapse2) - lapse2 * grad(lapse), d0) * dx,
    ])
    return {"sites": n, "target_sites": target, "constraint_residual": float(np.max(np.abs(h0))), "actual_brackets": actual.tolist(), "expected_brackets": expected.tolist(), "mixed_bracket_defect": float(abs(actual[1] - expected[1])), "max_defect": float(np.max(np.abs(actual - expected))), "status": "dealiased_smeared_algebra_diagnostic", "limitations": ["периодическая Fourier-схема", "3/2-dealiasing проверяет только выбранные нелинейные произведения", "аналитическое непрерывное замыкание не выведено"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "результаты" / "theta_psi_dealiased_smeared_algebra_report.json")
    args = parser.parse_args()
    report = {str(n): analyze(n) for n in (8, 16, 32, 64)}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
