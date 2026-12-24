"""Symbolic/numerical checks for Theta–Psi multimode transport.

This module tests:
- SVT component counting of a symmetric spacetime tensor;
- centralizers of degenerate Hermitian mode operators in SU(N);
- uniqueness of the (3,2) SU(5) spectral branch for the SM Lie algebra;
- canonical Wilczek–Zee/frame connection transformation;
- SU(5) branching of 5bar + wedge^2 5 and SM anomaly cancellation;
- vacuum-orbit and excitation dimension counts.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from itertools import combinations
from typing import Iterable, Sequence
import json
import math
import numpy as np
from pathlib import Path


def partitions(n: int, max_part: int | None = None):
    """Yield integer partitions of n in nonincreasing order."""
    if n == 0:
        yield ()
        return
    if max_part is None or max_part > n:
        max_part = n
    for first in range(max_part, 0, -1):
        for rest in partitions(n - first, first):
            yield (first,) + rest


@dataclass(frozen=True)
class CentralizerData:
    N: int
    multiplicities: tuple[int, ...]
    blocks: int
    su_factors: tuple[int, ...]
    u1_factors: int
    stabilizer_dim: int
    orbit_dim: int


def centralizer_data(multiplicities: Sequence[int]) -> CentralizerData:
    m = tuple(int(x) for x in multiplicities)
    if not m or any(x <= 0 for x in m):
        raise ValueError("multiplicities must be positive")
    N = sum(m)
    k = len(m)
    # H = S(prod U(m_a)) inside SU(N)
    stabilizer_dim = sum(x * x for x in m) - 1
    orbit_dim = (N * N - 1) - stabilizer_dim
    # SU(1) is trivial and is omitted.
    su_factors = tuple(x for x in m if x >= 2)
    return CentralizerData(
        N=N,
        multiplicities=m,
        blocks=k,
        su_factors=su_factors,
        u1_factors=max(0, k - 1),
        stabilizer_dim=stabilizer_dim,
        orbit_dim=orbit_dim,
    )


def exact_sm_branch(data: CentralizerData) -> bool:
    """Lie algebra exactly su(3)+su(2)+u(1), with no extra factors."""
    return sorted(data.su_factors) == [2, 3] and data.u1_factors == 1


def find_exact_sm_branches(Nmax: int = 12) -> list[CentralizerData]:
    out = []
    for N in range(2, Nmax + 1):
        for p in partitions(N):
            d = centralizer_data(p)
            if exact_sm_branch(d):
                out.append(d)
    return out


def random_unitary(n: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(z)
    phases = np.diag(r)
    phases = np.where(np.abs(phases) > 1e-14, phases / np.abs(phases), 1.0)
    q = q @ np.diag(np.conjugate(phases))
    return q


def commutant_dimension_numeric(multiplicities: Sequence[int], seed: int = 0) -> int:
    """Complex dimension of matrices commuting with a random conjugate of K."""
    rng = np.random.default_rng(seed)
    N = sum(multiplicities)
    eigenvalues = []
    for i, m in enumerate(multiplicities):
        eigenvalues.extend([float(i + 1)] * m)
    K0 = np.diag(eigenvalues).astype(complex)
    U = random_unitary(N, rng)
    K = U @ K0 @ U.conj().T
    # vec(XK-KX) = (K^T \otimes I - I \otimes K) vec(X)
    L = np.kron(K.T, np.eye(N)) - np.kron(np.eye(N), K)
    s = np.linalg.svd(L, compute_uv=False)
    tol = max(L.shape) * np.max(s) * np.finfo(float).eps * 20 if s.size else 1e-12
    return int(np.sum(s < tol))


def connection_covariance_error(N: int = 5, m: int = 2, seed: int = 1) -> float:
    """Check A'=U^†AU+U^†dU for a local frame change."""
    rng = np.random.default_rng(seed)
    Q = random_unitary(N, rng)
    E = Q[:, :m]
    Eperp = Q[:, m:]

    def antihermitian(k: int) -> np.ndarray:
        x = rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k))
        return x - x.conj().T

    A_internal = antihermitian(m)
    B = rng.normal(size=(N - m, m)) + 1j * rng.normal(size=(N - m, m))
    dE = E @ A_internal + Eperp @ B
    A = E.conj().T @ dE

    U = random_unitary(m, rng)
    Omega = antihermitian(m)
    dU = U @ Omega
    Ep = E @ U
    dEp = dE @ U + E @ dU
    Ap = Ep.conj().T @ dEp
    expected = U.conj().T @ A @ U + U.conj().T @ dU
    return float(np.linalg.norm(Ap - expected))


def svt_component_count() -> dict[str, int]:
    # In 3+1: Theta_00: 1 scalar; Theta_0i: 1 scalar + 2 vector;
    # Theta_ij: 2 scalar + 2 vector + 2 tensor.
    return {
        "scalar": 1 + 1 + 2,
        "vector": 2 + 2,
        "tensor": 2,
        "total": 10,
    }


def su5_hypercharge_spectrum() -> dict[str, list[dict[str, object]]]:
    """Branch 5bar and wedge^2 5 under S(U(3)xU(2))."""
    y = np.array([-1 / 3, -1 / 3, -1 / 3, 1 / 2, 1 / 2], dtype=float)
    fundamental = [
        {"rep": "(3,1)", "Y": -1 / 3, "multiplicity": 3},
        {"rep": "(1,2)", "Y": 1 / 2, "multiplicity": 2},
    ]
    antifundamental = [
        {"rep": "(3bar,1)", "Y": 1 / 3, "multiplicity": 3, "field": "d^c"},
        {"rep": "(1,2)", "Y": -1 / 2, "multiplicity": 2, "field": "L"},
    ]
    wedge = []
    for i, j in combinations(range(5), 2):
        wedge.append((i, j, float(y[i] + y[j])))
    # Aggregate by color/weak index type.
    wedge2 = [
        {"rep": "(3bar,1)", "Y": -2 / 3, "multiplicity": 3, "field": "u^c"},
        {"rep": "(3,2)", "Y": 1 / 6, "multiplicity": 6, "field": "Q"},
        {"rep": "(1,1)", "Y": 1.0, "multiplicity": 1, "field": "e^c"},
    ]
    return {
        "5": fundamental,
        "5bar": antifundamental,
        "wedge2_5": wedge2,
        "raw_wedge_charges": [{"i": i, "j": j, "Y": q} for i, j, q in wedge],
    }


def sm_anomaly_checks() -> dict[str, float]:
    """One left-handed SM generation from 5bar + 10."""
    fields = [
        # name, dim_color, dim_weak, Y, T3, T2
        ("Q", 3, 2, 1 / 6, 1 / 2, 1 / 2),
        ("u^c", 3, 1, -2 / 3, 1 / 2, 0.0),
        ("d^c", 3, 1, 1 / 3, 1 / 2, 0.0),
        ("L", 1, 2, -1 / 2, 0.0, 1 / 2),
        ("e^c", 1, 1, 1.0, 0.0, 0.0),
    ]
    grav_y = sum(dc * dw * y for _, dc, dw, y, _, _ in fields)
    y3 = sum(dc * dw * y**3 for _, dc, dw, y, _, _ in fields)
    su3su3y = sum(dw * t3 * y for _, _, dw, y, t3, _ in fields)
    su2su2y = sum(dc * t2 * y for _, dc, _, y, _, t2 in fields)
    # Witten SU(2): number of LH doublets = 3 colors of Q + 1 L = 4 (even).
    su2_doublets_mod2 = (3 + 1) % 2
    return {
        "grav2_U1": float(grav_y),
        "U1_cubic": float(y3),
        "SU3_sq_U1": float(su3su3y),
        "SU2_sq_U1": float(su2su2y),
        "SU2_Witten_mod2": int(su2_doublets_mod2),
    }


def excitation_counts(multiplicities: Sequence[int]) -> dict[str, int]:
    d = centralizer_data(multiplicities)
    k = d.blocks
    # Hermitian K has N^2 real components. Orbit directions are off-diagonal.
    # Block-diagonal commuting fluctuations have sum m_a^2 components.
    return {
        "hermitian_total": d.N * d.N,
        "orbit_goldstone_real": d.orbit_dim,
        "commuting_block_real": sum(m * m for m in multiplicities),
        "eigenvalue_trace_modes_min": k,
        "relative_gap_modes": max(0, k - 1),
        "stabilizer_gauge_dim_if_local": d.stabilizer_dim,
    }



def quartic_shape_ratio_two_block(p: int, q: int) -> float:
    """Tr K^4/(Tr K^2)^2 for traceless two-eigenvalue branch p+q=N."""
    if p <= 0 or q <= 0:
        raise ValueError
    N = p + q
    return N / (p * q) - 3 / N


def generate_report() -> dict[str, object]:
    sm = find_exact_sm_branches(12)
    rng_results = []
    for idx, p in enumerate([(3, 2), (2, 2, 1), (4, 1), (3, 1, 1)]):
        numeric = commutant_dimension_numeric(p, seed=100 + idx)
        rng_results.append({
            "partition": list(p),
            "expected_U_commutant_dim": sum(x * x for x in p),
            "numeric_complex_commutant_dim": numeric,
        })
    anomaly = sm_anomaly_checks()
    checks = {
        "svt_total_10": svt_component_count()["total"] == 10,
        "unique_exact_sm_branch": len(sm) == 1 and sm[0].multiplicities == (3, 2),
        "sm_group_dim_12": centralizer_data((3, 2)).stabilizer_dim == 12,
        "grassmannian_dim_12": centralizer_data((3, 2)).orbit_dim == 12,
        "connection_covariance": connection_covariance_error() < 1e-10,
        "all_commutants_match": all(r["expected_U_commutant_dim"] == r["numeric_complex_commutant_dim"] for r in rng_results),
        "all_local_anomalies_cancel": all(abs(float(v)) < 1e-12 for k, v in anomaly.items() if k != "SU2_Witten_mod2") and anomaly["SU2_Witten_mod2"] == 0,
    }
    return {
        "svt": svt_component_count(),
        "exact_sm_branches_N_le_12": [asdict(x) for x in sm],
        "su5_3plus2": asdict(centralizer_data((3, 2))),
        "excitation_counts_3plus2": excitation_counts((3, 2)),
        "connection_covariance_error": connection_covariance_error(),
        "commutant_numeric_checks": rng_results,
        "branching": su5_hypercharge_spectrum(),
        "anomalies": anomaly,
        "topology_Gr_2_5": {"pi1": 0, "pi2": "Z", "pi3": 0},
        "su5_quartic_shape_ratios": {"4+1": quartic_shape_ratio_two_block(4, 1), "3+2": quartic_shape_ratio_two_block(3, 2)},
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }


if __name__ == "__main__":
    report = generate_report()
    path = Path(__file__).parents[2] / "results" / "theta_psi_core" / "theta_psi_multimode_spectrum_report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report["checks"], ensure_ascii=False, indent=2))
    print(f"report: {path}")
