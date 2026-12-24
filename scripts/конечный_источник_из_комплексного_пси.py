"""Символьная проверка сферического источника из комплексного Ψ."""

import sympy as sp


def solve_weak_ground_state(
    radius=35.0, points=900, tolerance=2e-6, include_profile=False
):
    """Решить безразмерную слабую задачу с условием f(0)=1."""
    import numpy as np
    from scipy.integrate import cumulative_trapezoid, simpson, solve_bvp

    r = np.linspace(1e-4, radius, points)

    def equations(x, y, parameter):
        f, f_r, v, v_r = y
        eigenvalue = parameter[0]
        return np.vstack(
            (f_r, -2 * f_r / x - (v - eigenvalue) * f,
             v_r, -2 * v_r / x - f * f)
        )

    def boundaries(left, right, parameter):
        eigenvalue = parameter[0]
        decay = np.sqrt(eigenvalue)
        return np.array(
            [left[0] - 1, left[1], left[3],
             right[1] + (decay + 1 / radius) * right[0],
             right[3] + right[2] / radius]
        )

    guess = np.zeros((4, points))
    guess[0] = np.exp(-r)
    guess[1] = -np.exp(-r)
    guess[1, 0] = 0
    guess[2] = 2 / (1 + r / 5)
    guess[3] = -2 / (5 * (1 + r / 5) ** 2)
    guess[3, 0] = 0
    solution = solve_bvp(
        equations, boundaries, r, guess, p=[1.0],
        tol=tolerance, max_nodes=20_000
    )
    x = solution.x
    f, f_r, v, _ = solution.y
    kinetic = 4 * np.pi * simpson(0.5 * x**2 * f_r**2, x=x)
    attraction = 4 * np.pi * simpson(-0.25 * x**2 * v * f**2, x=x)
    charge_norm = 4 * np.pi * simpson(x**2 * f**2, x=x)
    cumulative = 4 * np.pi * cumulative_trapezoid(x**2 * f**2, x=x, initial=0)
    radii = {
        fraction: float(np.interp(fraction * charge_norm, cumulative, x))
        for fraction in (0.5, 0.9, 0.99)
    }
    nodes = int(np.count_nonzero(f[:-1] * f[1:] < 0))
    result = {
        "success": solution.success,
        "eigenvalue": float(solution.p[0]),
        "central_v": float(v[0]),
        "charge_norm": float(charge_norm),
        "kinetic": float(kinetic),
        "attraction": float(attraction),
        "virial": float(2 * kinetic + attraction),
        "nodes": nodes,
        "radii": radii,
    }
    if include_profile:
        result["radius_grid"] = x
        result["amplitude"] = f
        result["potential"] = v
    return result


def family_invariants(solution):
    """Безразмерные коэффициенты физического семейства."""
    import numpy as np

    norm = solution["charge_norm"]
    return {
        "central_u_over_binding": (
            solution["central_v"] / solution["eigenvalue"]
        ),
        "mass_radius_50": norm * solution["radii"][0.5] / (8 * np.pi),
        "mass_radius_90": norm * solution["radii"][0.9] / (8 * np.pi),
        "mass_radius_99": norm * solution["radii"][0.99] / (8 * np.pi),
    }


def radial_fixed_charge_spectrum(points=180, radius=20.0):
    """Низшие собственные числа радиальной второй вариации."""
    import numpy as np
    from scipy.linalg import eigh, null_space

    solution = solve_weak_ground_state(include_profile=True)
    step = radius / (points + 1)
    x = step * np.arange(1, points + 1)
    amplitude = np.interp(
        x, solution["radius_grid"], solution["amplitude"]
    )
    potential = np.interp(
        x, solution["radius_grid"], solution["potential"]
    )
    diagonal = np.full(points, 2.0)
    off_diagonal = np.full(points - 1, -1.0)
    radial_kinetic = (
        np.diag(diagonal)
        + np.diag(off_diagonal, 1)
        + np.diag(off_diagonal, -1)
    ) / step**2
    poisson_green = np.minimum.outer(x, x)
    amplitude_matrix = np.diag(amplitude)
    hessian = (
        radial_kinetic
        + np.diag(solution["eigenvalue"] - potential)
        - 2 * step * amplitude_matrix @ poisson_green @ amplitude_matrix
    )
    charge_direction = x * amplitude
    fixed_charge_basis = null_space(charge_direction.reshape(1, -1))
    reduced = fixed_charge_basis.T @ hessian @ fixed_charge_basis
    return eigh(reduced, eigvals_only=True, subset_by_index=[0, 4])


def reduced_density():
    u, f, fp, omega, c = sp.symbols("u f fp omega c", real=True)
    a = sp.symbols("A", positive=True)
    d = sp.Function("d")(u)
    w = sp.Function("W")(f)
    s = sp.exp(-u)
    matter = omega**2 * f**2 / (2 * s) - s * c**2 * d * fp**2 / 2 - s * w
    source = sp.simplify(sp.diff(matter, u))
    expected = (
        omega**2 * f**2 / (2 * s)
        + s * c**2 * (d - sp.diff(d, u)) * fp**2 / 2
        + s * w
    )
    return {
        "matter": matter,
        "source": source,
        "source_expected": expected,
        "source_residual": sp.simplify(source - expected),
        "a": a,
    }


def weak_amplitude_residual():
    u, f, lap_f, grad_dot, mu, eps, c = sp.symbols(
        "u f lap_f grad_dot mu eps c", real=True
    )
    omega = mu - eps
    # div[(1-3u) grad F] to first order
    divergence = (1 - 3 * u) * lap_f - 3 * grad_dot
    residual = (
        c**2 * divergence
        + omega**2 * (1 + u) * f
        - (1 - u) * mu**2 * f
    )
    leading = c**2 * lap_f + 2 * mu * (mu * u - eps) * f
    return sp.expand(residual), leading


def free_profile_identity():
    grad_norm, norm, mu, omega, c = sp.symbols(
        "grad_norm norm mu omega c", nonnegative=True
    )
    return c**2 * grad_norm + (mu**2 - omega**2) * norm


if __name__ == "__main__":
    data = reduced_density()
    print("Остаток в источнике u:", data["source_residual"])
    print("Тождество свободного профиля:", free_profile_identity())
    ground_state = solve_weak_ground_state()
    print("Слабое основное состояние:", ground_state)
    print("Инварианты семейства:", family_invariants(ground_state))
    print("Радиальный спектр:", radial_fixed_charge_spectrum())
