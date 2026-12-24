"""Проверки минимальной скалярной статической ветви Θ–Ψ."""

import sympy as sp


def exterior_solution():
    """Безмассовое сферическое поле u и ход процессов s=exp(-u)."""
    radius, gravitational, mass, c = sp.symbols("R G M c", positive=True)
    strength = gravitational * mass / c**2
    field = strength / radius
    rate = sp.exp(-field)
    laplacian = sp.simplify(
        sp.diff(field, radius, 2) + 2 * sp.diff(field, radius) / radius
    )
    return {
        "radius": radius,
        "gravitational": gravitational,
        "mass": mass,
        "c": c,
        "strength": strength,
        "field": field,
        "rate": rate,
        "laplacian": laplacian,
        "center_limit": sp.limit(rate, radius, 0, dir="+"),
        "mass_limit": sp.limit(rate, mass, sp.oo),
    }


def exterior_energy():
    """Каноническая энергия поля снаружи радиуса источника."""
    result = exterior_solution()
    surface = sp.symbols("R_s", positive=True)
    weight = result["c"]**2 / (4 * sp.pi * result["gravitational"])
    density = weight * result["c"]**2 * sp.diff(
        result["field"], result["radius"]
    )**2 / 2
    energy = sp.simplify(sp.integrate(
        4 * sp.pi * result["radius"]**2 * density,
        (result["radius"], surface, sp.oo),
    ))
    return {
        **result,
        "surface": surface,
        "weight": weight,
        "density": density,
        "energy": energy,
        "collapse_limit": sp.limit(energy, surface, 0, dir="+"),
    }


def weak_observable_coefficients():
    """Коэффициенты слабого статического поля первого порядка."""
    potential, beta_symbol = sp.symbols("q beta", real=True)
    temporal_rate = sp.exp(-potential)
    temporal_form = sp.series(
        temporal_rate**2, potential, 0, 3
    ).removeO()
    spatial_response = 1 - 2 * potential
    spatial_form = sp.series(
        1 / spatial_response, potential, 0, 2
    ).removeO()
    beta = sp.solve(sp.Eq(
        temporal_form.coeff(potential, 2), 2 * beta_symbol
    ), beta_symbol)[0]
    gamma = spatial_form.coeff(potential, 1) / 2
    return {
        "potential": potential,
        "temporal_rate": temporal_rate,
        "temporal_form": temporal_form,
        "spatial_response": spatial_response,
        "spatial_form": spatial_form,
        "beta": beta,
        "gamma": gamma,
    }


def compression_time_bound():
    """Нижняя оценка хода удалённого процесса при сферическом сжатии."""
    radius, cutoff, initial, strength, local_speed = sp.symbols(
        "R epsilon R_i mu V", positive=True
    )
    inverse_speed = sp.exp(strength / radius) / local_speed
    elementary_lower_bound = strength**2 / (local_speed * radius**2)
    bound_integral = sp.integrate(
        elementary_lower_bound, (radius, cutoff, initial)
    )
    return {
        "radius": radius,
        "cutoff": cutoff,
        "initial": initial,
        "strength": strength,
        "local_speed": local_speed,
        "inverse_speed": inverse_speed,
        "elementary_lower_bound": elementary_lower_bound,
        "bound_integral": bound_integral,
        "limit": sp.limit(bound_integral, cutoff, 0, dir="+"),
    }


def packet_lagrangian_expansion():
    """Прямое разложение действия массивного пакета до первого ПН порядка."""
    epsilon = sp.symbols("epsilon", positive=True)
    field, speed_squared, mass, c = sp.symbols("u y m c", positive=True)
    rate_squared = sp.exp(-2 * epsilon * field)
    response = 1 - 2 * epsilon * field
    proper_rate = sp.sqrt(
        rate_squared - epsilon * speed_squared / response
    )
    lagrangian = -mass * c**2 * proper_rate
    expansion = sp.series(lagrangian, epsilon, 0, 3).removeO()
    coefficient = sp.expand(expansion).coeff(epsilon, 2)
    expected = mass * c**2 * (
        speed_squared**2 / 8
        + 3 * field * speed_squared / 2
        - field**2 / 2
    )
    return {
        "epsilon": epsilon,
        "field": field,
        "speed_squared": speed_squared,
        "mass": mass,
        "c": c,
        "proper_rate": proper_rate,
        "lagrangian": lagrangian,
        "expansion": expansion,
        "post_newtonian": coefficient,
        "expected": expected,
    }


def light_deflection():
    """Отклонение луча из слабого показателя n=1+2GM/(c²R)."""
    coordinate = sp.symbols("z", real=True)
    impact, strength = sp.symbols("b mu", positive=True)
    radius = sp.sqrt(impact**2 + coordinate**2)
    index_excess = 2 * strength / radius
    transverse_gradient = sp.diff(index_excess, impact)
    angle = sp.simplify(-sp.integrate(
        transverse_gradient, (coordinate, -sp.oo, sp.oo)
    ))
    return {
        "coordinate": coordinate,
        "impact": impact,
        "strength": strength,
        "radius": radius,
        "index_excess": index_excess,
        "transverse_gradient": transverse_gradient,
        "angle": angle,
    }
