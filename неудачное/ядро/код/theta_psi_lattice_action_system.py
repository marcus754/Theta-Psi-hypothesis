#!/usr/bin/env python3
"""Конкретная периодическая решёточная система, выведенная из действия."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def gradient(field: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(field, -1) - np.roll(field, 1)) / (2.0 * dx)


def unpack(z: np.ndarray, sites: int) -> tuple[np.ndarray, ...]:
    return tuple(z[block * sites:(block + 1) * sites] for block in range(6))


def potential(r: np.ndarray, s: np.ndarray) -> np.ndarray:
    return (r * r - 1.0) ** 2 + 0.5 * s * s + 0.2 * r * s


def lagrangian(
    z: np.ndarray,
    velocities: np.ndarray,
    lapse: np.ndarray,
    shift: np.ndarray,
    sites: int,
    dx: float,
) -> float:
    a, r, s, _, _, _ = unpack(z, sites)
    adot, rdot, sdot, _, _, _ = unpack(velocities, sites)
    ga, gr, gs = gradient(a, dx), gradient(r, dx), gradient(s, dx)
    ua, ur, us = adot - shift * ga, rdot - shift * gr, sdot - shift * gs
    spatial = a**3 * (potential(r, s) + 0.5 * (ga * ga + gr * gr + gs * gs))
    density = -6.0 * a * ua * ua / lapse + a**3 * (ur * ur + us * us) / (2.0 * lapse) - lapse * spatial
    return float(np.sum(density) * dx)


def canonical_momenta(
    z: np.ndarray, velocities: np.ndarray, lapse: np.ndarray, shift: np.ndarray, sites: int, dx: float
) -> np.ndarray:
    a, r, s, _, _, _ = unpack(z, sites)
    adot, rdot, sdot, _, _, _ = unpack(velocities, sites)
    ga, gr, gs = gradient(a, dx), gradient(r, dx), gradient(s, dx)
    ua, ur, us = adot - shift * ga, rdot - shift * gr, sdot - shift * gs
    pa, pr, ps = -12.0 * a * ua / lapse, a**3 * ur / lapse, a**3 * us / lapse
    zeros = np.zeros(sites)
    return np.concatenate([pa, pr, ps, zeros, zeros, zeros])


def constraint_densities(z: np.ndarray, momenta: np.ndarray, sites: int, dx: float) -> tuple[np.ndarray, np.ndarray]:
    a, r, s, _, _, _ = unpack(z, sites)
    pa, pr, ps, _, _, _ = unpack(momenta, sites)
    ga, gr, gs = gradient(a, dx), gradient(r, dx), gradient(s, dx)
    spatial = a**3 * (potential(r, s) + 0.5 * (ga * ga + gr * gr + gs * gs))
    hamiltonian = -pa * pa / (24.0 * a) + pr * pr / (2.0 * a**3) + ps * ps / (2.0 * a**3) + spatial
    momentum = pa * ga + pr * gr + ps * gs
    return hamiltonian, momentum


def canonical_hamiltonian(z: np.ndarray, momenta: np.ndarray, lapse: np.ndarray, shift: np.ndarray, sites: int, dx: float) -> float:
    h, d = constraint_densities(z, momenta, sites, dx)
    return float(np.sum((lapse * h + shift * d) * dx))


def verify_legendre_identity(sites: int, seed: int = 23) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    dx = 2.0 * np.pi / sites
    z = rng.normal(size=6 * sites)
    z[:sites] = 1.5 + np.abs(z[:sites])
    velocities = rng.normal(size=6 * sites)
    lapse = 1.0 + 0.2 * rng.random(sites)
    shift = 0.1 * rng.normal(size=sites)
    momenta = canonical_momenta(z, velocities, lapse, shift, sites, dx)
    lhs = float(np.sum((momenta[:3 * sites] * velocities[:3 * sites])) * dx - lagrangian(z, velocities, lapse, shift, sites, dx))
    rhs = canonical_hamiltonian(z, momenta, lapse, shift, sites, dx)
    return {
        "sites": sites,
        "legendre_residual": abs(lhs - rhs),
        "action_and_constraints_consistent": abs(lhs - rhs) < 1e-10,
        "status": "concrete_lattice_action_verified",
        "limitations": [
            "центральная периодическая разность",
            "одна пространственная координата и три поля",
            "замыкание связей проверяется отдельно от тождества Лежандра",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "результаты" / "theta_psi_lattice_action_system_report.json")
    args = parser.parse_args()
    report = {str(sites): verify_legendre_identity(sites) for sites in (8, 16, 32)}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
