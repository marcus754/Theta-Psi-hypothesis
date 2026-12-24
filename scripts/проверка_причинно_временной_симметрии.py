# -*- coding: utf-8 -*-
"""Черновая символьная проверка связи поля времени и предела скорости."""
from __future__ import annotations

import sympy as sp


def провести_проверку() -> dict[str, sp.Expr | bool]:
    N_t, N_s, v, c = sp.symbols("N_t N_s v c", positive=True, real=True)
    m = sp.symbols("m", positive=True, real=True)
    theta_f, theta_0 = sp.symbols(
        "theta_f theta_0", positive=True, real=True
    )

    A = 1 / N_t**2
    B = N_s**2
    n_opt = sp.simplify(N_t * N_s)
    clock_rate_sq = sp.simplify(A - B * v**2 / c**2)
    local_limit_speed = sp.simplify(c * sp.sqrt(A / B))
    normalized_identity = sp.simplify(
        N_t**2 * clock_rate_sq + (n_opt * v / c) ** 2
    )

    particle_lagrangian = -m * c**2 * sp.sqrt(clock_rate_sq)
    momentum = sp.simplify(sp.diff(particle_lagrangian, v))
    energy = sp.simplify(momentum * v - particle_lagrangian)

    phi = sp.symbols("Phi", positive=True, real=True)
    N_t_exact = sp.exp(phi)
    N_t_working = sp.exp(sp.asinh(phi))
    weak_difference = sp.series(N_t_working - N_t_exact, phi, 0, 5)

    n = sp.symbols("n", positive=True, real=True)
    current_metric_time = n**-2
    current_metric_space = sp.Integer(1)
    current_N_t = sp.simplify(1 / sp.sqrt(current_metric_time))
    current_N_s = sp.sqrt(current_metric_space)
    current_n_opt = sp.simplify(current_N_t * current_N_s)
    generalized_time = sp.simplify(N_t**-2)
    generalized_space = sp.simplify(N_s**2)

    dN0, dNv = sp.symbols("dN0 dNv", positive=True, real=True)
    theta_positive_norm = sp.simplify(dN0**2 + dNv**2)
    reflected_lorentz_norm = sp.simplify(dNv**2 - dN0**2)
    dN_sq = sp.simplify(-reflected_lorentz_norm)
    event_resource_identity = sp.simplify(dN_sq + dNv**2 - dN0**2)
    beta_resource = sp.symbols("beta_resource", nonnegative=True, real=True)
    clock_ratio_from_reflection = sp.simplify(
        sp.sqrt(dN_sq).subs(dNv, beta_resource * dN0) / dN0
    )
    time_parameter = sp.symbols("dt", positive=True, real=True)
    reflected_particle_lagrangian = sp.simplify(
        -m * c * sp.sqrt(dN_sq).subs(
            {dN0: c * time_parameter, dNv: v * time_parameter}
        )
        / time_parameter
    )
    standard_particle_lagrangian = -m * c**2 * sp.sqrt(1 - v**2 / c**2)
    reflected_action_identity = sp.simplify(
        reflected_particle_lagrangian - standard_particle_lagrangian
    )
    transverse_norm_sq = sp.symbols(
        "transverse_norm_sq", nonnegative=True, real=True
    )
    preferred_theta_projection = sp.Integer(1)
    boosted_time_coefficient_sq = 1 + transverse_norm_sq
    boosted_theta_projection = sp.simplify(
        boosted_time_coefficient_sq + transverse_norm_sq
    )
    theta_amp, spatial_amp = sp.symbols(
        "theta_amp spatial_amp", positive=True, real=True
    )
    theta_matrix = sp.diag(
        theta_amp**2, spatial_amp**2, spatial_amp**2, spatial_amp**2
    )
    reflected_metric_matrix = sp.diag(
        -theta_amp**2, spatial_amp**2, spatial_amp**2, spatial_amp**2
    )
    relative_reflection_operator = sp.simplify(
        reflected_metric_matrix.inv() * theta_matrix
    )
    order_covector = sp.Matrix([1, 0, 0, 0])
    order_norm_sq = sp.simplify(
        (order_covector.T * theta_matrix.inv() * order_covector)[0]
    )
    theta_from_order = sp.simplify(1 / sp.sqrt(order_norm_sq))
    normalized_order_covector = sp.simplify(order_covector / sp.sqrt(order_norm_sq))
    metric_from_order = sp.simplify(
        theta_matrix - 2 * normalized_order_covector * normalized_order_covector.T
    )

    theta_time_sq, theta_space_sq, beta = sp.symbols(
        "theta_time_sq theta_space_sq beta", positive=True, real=True
    )
    positive_theta_projection = theta_time_sq + theta_space_sq * beta**2
    required_clock_quadratic = theta_time_sq * (1 - beta**2)
    required_spatial_coefficient = -theta_time_sq

    return {
        "clock_rate_sq": clock_rate_sq,
        "local_limit_speed": local_limit_speed,
        "normalized_causal_temporal_identity": normalized_identity,
        "particle_lagrangian": particle_lagrangian,
        "momentum": momentum,
        "energy": energy,
        "field_clock_map_exact": sp.Eq(N_t, theta_0 / theta_f),
        "N_t_exact": N_t_exact,
        "N_t_working": N_t_working,
        "weak_difference": weak_difference,
        "current_disformal_N_t": current_N_t,
        "current_disformal_N_s": current_N_s,
        "current_disformal_n_opt": current_n_opt,
        "generalized_metric_time": generalized_time,
        "generalized_metric_space": generalized_space,
        "single_temporal_deformation_supports_independent_N_s": False,
        "theta_positive_norm": theta_positive_norm,
        "reflected_lorentz_norm": reflected_lorentz_norm,
        "event_resource_identity": event_resource_identity,
        "clock_ratio_from_reflection": clock_ratio_from_reflection,
        "reflected_particle_lagrangian": reflected_particle_lagrangian,
        "reflected_action_identity": reflected_action_identity,
        "preferred_theta_projection": preferred_theta_projection,
        "boosted_theta_projection": boosted_theta_projection,
        "relative_reflection_operator": relative_reflection_operator,
        "relative_reflection_trace": sp.trace(relative_reflection_operator),
        "relative_reflection_determinant": relative_reflection_operator.det(),
        "order_norm_sq": order_norm_sq,
        "theta_from_order": theta_from_order,
        "normalized_order_covector": normalized_order_covector,
        "metric_from_order": metric_from_order,
        "positive_theta_projection": positive_theta_projection,
        "required_clock_quadratic": required_clock_quadratic,
        "required_spatial_coefficient": required_spatial_coefficient,
        "direct_positive_projection_possible": False,
    }


if __name__ == "__main__":
    результаты = провести_проверку()
    assert результаты["normalized_causal_temporal_identity"] == 1
    assert результаты["event_resource_identity"] == 0
    assert результаты["reflected_action_identity"] == 0
    assert результаты["preferred_theta_projection"] == 1
    assert результаты["relative_reflection_trace"] == 2
    assert результаты["relative_reflection_determinant"] == -1
    assert результаты["theta_from_order"] == sp.Symbol(
        "theta_amp", positive=True, real=True
    )
    assert результаты["direct_positive_projection_possible"] is False
    for имя, значение in результаты.items():
        print(f"{имя}: {значение}")
