#!/usr/bin/env python3
"""Staggered-дискретизация единого действия на периодическом кольце.

Поля и lapse находятся в узлах, пространственные градиенты и shift — на
рёбрах. Все члены действия строятся из средних соседних узлов и реберных
разностей. Это кандидат на дискретное суммирование по частям.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def edge_average(field: np.ndarray) -> np.ndarray:
    return 0.5 * (field + np.roll(field, -1))


def edge_gradient(field: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(field, -1) - field) / dx


def potential(r: np.ndarray, s: np.ndarray) -> np.ndarray:
    return (r * r - 1.0) ** 2 + 0.5 * s * s + 0.2 * r * s


def action(z: np.ndarray, zdot: np.ndarray, lapse: np.ndarray, shift: np.ndarray, sites: int, dx: float) -> float:
    fields = z[:3 * sites].reshape(sites, 3)
    speeds = zdot[:3 * sites].reshape(sites, 3)
    a, r, s = fields.T
    adot, rdot, sdot = speeds.T
    ae, re, se = (edge_average(x) for x in (a, r, s))
    Na = edge_average(lapse)
    ua = edge_average(adot) - shift * edge_gradient(a, dx)
    ur = edge_average(rdot) - shift * edge_gradient(r, dx)
    us = edge_average(sdot) - shift * edge_gradient(s, dx)
    ga, gr, gs = edge_gradient(a, dx), edge_gradient(r, dx), edge_gradient(s, dx)
    spatial = ae**3 * (potential(re, se) + 0.5 * (ga * ga + gr * gr + gs * gs))
    density = -6.0 * ae * ua * ua / Na + ae**3 * (ur * ur + us * us) / (2.0 * Na) - Na * spatial
    return float(np.sum(density) * dx)


def numerical_momenta(z: np.ndarray, zdot: np.ndarray, lapse: np.ndarray, shift: np.ndarray, sites: int, dx: float) -> np.ndarray:
    out = np.zeros(6 * sites)
    for i in range(3 * sites):
        plus, minus = zdot.copy(), zdot.copy()
        plus[i] += 1e-6; minus[i] -= 1e-6
        out[i] = (action(z, plus, lapse, shift, sites, dx) - action(z, minus, lapse, shift, sites, dx)) / 2e-6
    return out


def shift_variation(z: np.ndarray, zdot: np.ndarray, lapse: np.ndarray, shift: np.ndarray, sites: int, dx: float) -> np.ndarray:
    out = np.zeros(sites)
    for i in range(sites):
        plus, minus = shift.copy(), shift.copy()
        plus[i] += 1e-6; minus[i] -= 1e-6
        out[i] = (action(z, zdot, lapse, plus, sites, dx) - action(z, zdot, lapse, minus, sites, dx)) / 2e-6
    return out


def verify_staggered_action(sites: int, seed: int = 41) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    dx = 2.0 * np.pi / sites
    z = rng.normal(size=6 * sites); z[:sites] = 1.5 + np.abs(z[:sites])
    zdot = rng.normal(size=6 * sites)
    lapse = 1.0 + 0.2 * rng.random(sites)
    shift = 0.1 * rng.normal(size=sites)
    p = numerical_momenta(z, zdot, lapse, shift, sites, dx)
    beta_variation = shift_variation(z, zdot, lapse, shift, sites, dx)
    legendre = float(np.dot(p[:3 * sites], zdot[:3 * sites]) - action(z, zdot, lapse, shift, sites, dx))
    return {
        "sites": sites,
        "legendre_value": legendre,
        "primary_lapse_constraints": sites,
        "primary_shift_constraints": sites,
        "shift_variation_norm": float(np.linalg.norm(beta_variation)),
        "placement": "поля и lapse на узлах; градиенты и shift на рёбрах",
        "status": "staggered_action_constructed",
        "limitations": [
            "импульсы получены численной вариацией",
            "полевая алгебра связей ещё требует отдельного вывода",
            "периодическое кольцо",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "результаты" / "theta_psi_staggered_action_report.json")
    args = parser.parse_args()
    report = {str(n): verify_staggered_action(n) for n in (8, 16, 32)}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
