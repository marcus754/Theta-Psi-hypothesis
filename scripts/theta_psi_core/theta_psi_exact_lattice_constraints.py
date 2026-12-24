#!/usr/bin/env python3
"""Точные однородные решёточные решения связей и их алгебра.

Используется ADM-знак гравитационного импульса: его вклад в гамильтонову
связь отрицателен. При постоянных полях и нулевых импульсах скалярных мод
импульсная связь обращается в ноль, а гамильтонова связь решается аналитически
по p_a на каждом узле. Это даёт точные, с машинной точностью, состояния
решётки, на которых можно отдельно измерять дефект дискретной алгебры.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _potential(r: float, s: float, lam: float = 4.0, v: float = 1.0, ms: float = 1.0, g: float = 0.2) -> float:
    return lam * (r * r - v * v) ** 2 / 4.0 + ms * ms * s * s / 2.0 + g * r * s


def exact_homogeneous_state(sites: int, a0: float = 1.4, r0: float = 0.3, s0: float = 0.15) -> np.ndarray:
    if a0 <= 0:
        raise ValueError("a0 должно быть положительным")
    potential = _potential(r0, s0)
    if potential <= 0:
        raise ValueError("для этой аналитической ветви потенциал должен быть положительным")
    fields = np.tile([a0, r0, s0], (sites, 1))
    momenta = np.zeros((sites, 3))
    # H_i = -p_a^2/(24 a) + a^3 V = 0 при M=1.
    momenta[:, 0] = np.sqrt(24.0 * a0**4 * potential)
    return np.concatenate([fields.ravel(), momenta.ravel()])


def exact_inhomogeneous_state(sites: int, a0: float = 1.4) -> np.ndarray:
    """Неоднородное точное состояние: R и s меняются по периодической решётке."""
    x = 2.0 * np.pi * np.arange(sites) / sites
    dx = 2.0 * np.pi / sites
    a = np.full(sites, a0)
    r = 0.3 + 0.2 * np.sin(x)
    s = 0.15 * np.cos(2.0 * x)
    grad = lambda field: (np.roll(field, -1) - np.roll(field, 1)) / (2.0 * dx)
    gr, gs = grad(r), grad(s)
    potential = _potential(r, s)
    gradient_energy = 0.5 * a**3 * (gr * gr + gs * gs)
    positive_energy = a**3 * potential + gradient_energy
    if np.any(positive_energy <= 0):
        raise ValueError("неоднородный профиль должен иметь положительную энергию на каждом узле")
    fields = np.column_stack([a, r, s])
    momenta = np.zeros((sites, 3))
    momenta[:, 0] = np.sqrt(24.0 * a * positive_energy)
    return np.concatenate([fields.ravel(), momenta.ravel()])


def exact_constraints(z: np.ndarray, sites: int, dx: float = 1.0) -> np.ndarray:
    fields = z[: 3 * sites].reshape(sites, 3)
    momenta = z[3 * sites :].reshape(sites, 3)
    a, r, s = fields.T
    pa, pr, ps = momenta.T
    grad = lambda x: (np.roll(x, -1) - np.roll(x, 1)) / (2.0 * dx)
    ga, gr, gs = grad(a), grad(r), grad(s)
    potential = _potential(r, s)
    gradient_energy = 0.5 * a**3 * (ga * ga + gr * gr + gs * gs)
    hamiltonian = -pa * pa / (24.0 * a) + pr * pr / (2.0 * a**3) + ps * ps / (2.0 * a**3) + a**3 * potential + gradient_energy
    momentum = pa * ga + pr * gr + ps * gs
    return np.concatenate([hamiltonian, momentum])


def _gradient(function, z: np.ndarray, step: float = 1e-6) -> np.ndarray:
    out = np.zeros((function(z).size, z.size))
    for i in range(z.size):
        plus = z.copy(); minus = z.copy()
        plus[i] += step; minus[i] -= step
        out[:, i] = (function(plus) - function(minus)) / (2.0 * step)
    return out


def analyze_exact_state(sites: int) -> dict[str, Any]:
    z = exact_homogeneous_state(sites)
    cfun = lambda x: exact_constraints(x, sites)
    residual = cfun(z)
    jacobian = _gradient(cfun, z)
    dim = 3 * sites
    poisson = np.zeros((2 * dim, 2 * dim))
    poisson[:dim, dim:] = np.eye(dim)
    poisson[dim:, :dim] = -np.eye(dim)
    bracket_matrix = jacobian @ poisson @ jacobian.T
    return {
        "sites": sites,
        "constraint_count": 2 * sites,
        "max_hamiltonian_residual": float(np.max(np.abs(residual[:sites]))),
        "max_momentum_residual": float(np.max(np.abs(residual[sites:]))),
        "constraint_jacobian_rank": int(np.linalg.matrix_rank(jacobian, tol=1e-7)),
        "expected_homogeneous_rank": 2 * sites - 2,
        "homogeneous_zero_mode_deficiency": 2,
        "bracket_antisymmetry_error": float(np.linalg.norm(bracket_matrix + bracket_matrix.T)),
        "state_is_exact_to_tolerance": bool(np.max(np.abs(residual)) < 1e-10),
        "status": "exact_lattice_constraint_state",
        "interpretation": "точное однородное решение дискретных связей; не общее неоднородное решение",
        "limitations": [
            "гравитационная часть сведена к одному масштабному полю на узел",
            "решение однородное и периодическое",
            "малый дефект скобок здесь проверяет только антисимметрию численного Якобиана",
            "полное замыкание непрерывной алгебры не следует автоматически",
        ],
    }


def analyze_inhomogeneous_state(sites: int) -> dict[str, Any]:
    z = exact_inhomogeneous_state(sites)
    residual = exact_constraints(z, sites, dx=2.0 * np.pi / sites)
    dim = 3 * sites
    jacobian = _gradient(lambda x: exact_constraints(x, sites, dx=2.0 * np.pi / sites), z)
    return {
        "sites": sites,
        "max_hamiltonian_residual": float(np.max(np.abs(residual[:sites]))),
        "max_momentum_residual": float(np.max(np.abs(residual[sites:]))),
        "constraint_jacobian_rank": int(np.linalg.matrix_rank(jacobian, tol=1e-7)),
        "expected_full_constraint_rank": 2 * sites,
        "fields_are_inhomogeneous": True,
        "state_is_exact_to_tolerance": bool(np.max(np.abs(residual)) < 1e-10),
        "status": "exact_inhomogeneous_lattice_constraint_state",
        "limitations": [
            "решение построено для выбранного периодического профиля",
            "пространственная метрика a оставлена однородной",
            "полное замыкание непрерывной алгебры ещё не доказано",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_exact_lattice_constraints_report.json")
    args = parser.parse_args()
    report = {
        "homogeneous": {str(sites): analyze_exact_state(sites) for sites in (4, 6, 8, 16)},
        "inhomogeneous": {str(sites): analyze_inhomogeneous_state(sites) for sites in (8, 16, 32)},
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
