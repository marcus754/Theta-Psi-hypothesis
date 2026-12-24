"""Numerical sanity checks for the kinematic Theta–Psi core v0.1.

Checks for random positive-definite Theta, nonzero phase covector w and n>0:
1. g has Lorentzian signature (-,+,+,+)
2. the analytic inverse is correct
3. det(g) = -det(Theta)/n**2
4. g(u,u) = -1/n**2
"""
from __future__ import annotations

import numpy as np


def build_metric(theta: np.ndarray, w: np.ndarray, n: float):
    if theta.shape != (4, 4) or w.shape != (4,):
        raise ValueError("Expected theta=(4,4), w=(4,)")
    if n <= 0:
        raise ValueError("n must be positive")
    theta_inv = np.linalg.inv(theta)
    x = float(w @ theta_inv @ w)
    if x <= 0:
        raise ValueError("Theta must be positive definite and w nonzero")
    u_cov = w / np.sqrt(x)
    u_contra = theta_inv @ u_cov
    g = theta - (1.0 + 1.0 / n**2) * np.outer(u_cov, u_cov)
    g_inv_formula = theta_inv - (1.0 + n**2) * np.outer(u_contra, u_contra)
    return g, g_inv_formula, u_cov, u_contra


def one_trial(rng: np.random.Generator) -> dict[str, float | tuple[int, int]]:
    a = rng.normal(size=(4, 4))
    theta = a.T @ a + 0.5 * np.eye(4)
    w = rng.normal(size=4)
    n = float(np.exp(rng.normal()))

    g, g_inv, _, u = build_metric(theta, w, n)
    eig = np.linalg.eigvalsh(g)
    signature = (int(np.sum(eig < 0)), int(np.sum(eig > 0)))

    inverse_error = float(np.max(np.abs(g @ g_inv - np.eye(4))))
    determinant_error = float(
        abs(np.linalg.det(g) + np.linalg.det(theta) / n**2)
        / max(1.0, abs(np.linalg.det(g)))
    )
    clock_error = float(abs(u @ g @ u + 1.0 / n**2))

    return {
        "signature": signature,
        "inverse_error": inverse_error,
        "determinant_error": determinant_error,
        "clock_error": clock_error,
    }


def main() -> None:
    rng = np.random.default_rng(20260626)
    trials = [one_trial(rng) for _ in range(1000)]
    assert all(t["signature"] == (1, 3) for t in trials)
    assert max(float(t["inverse_error"]) for t in trials) < 1e-9
    assert max(float(t["determinant_error"]) for t in trials) < 1e-9
    assert max(float(t["clock_error"]) for t in trials) < 1e-9
    print("All 1000 Theta–Psi kinematic checks passed.")


if __name__ == "__main__":
    main()
