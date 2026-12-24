"""Сильнополевые орбиты вне источника при s=exp(-m/r), d=s^2."""

import sympy as sp


def photon_orbit():
    """Радиус и предельный прицельный параметр кругового луча."""
    m, r = sp.symbols("m r", positive=True)
    refractive_index = sp.exp(2 * m / r)
    condition = sp.factor(sp.diff(r * refractive_index, r) / refractive_index)
    radius = sp.solve(condition, r)[0]
    impact = sp.simplify((r * refractive_index).subs(r, radius))
    return condition, radius, impact


def massive_circular_orbits():
    """Удельный момент, граница устойчивости и её частота."""
    q = sp.symbols("q", positive=True)
    q_stable = (sp.Integer(3) - sp.sqrt(5)) / 4
    radius_over_m = sp.simplify(1 / q_stable)
    frequency_m_over_c = sp.sqrt(
        q_stable**3 * sp.exp(-4 * q_stable) / (1 - q_stable)
    )
    angular_momentum_shape = sp.exp(2 * q) / (q * (1 - 2 * q))
    condition = sp.factor(sp.diff(angular_momentum_shape, q))
    return {
        "condition": condition,
        "q": q_stable,
        "radius_over_m": radius_over_m,
        "frequency_m_over_c": frequency_m_over_c,
    }


def reference_differences():
    """Относительные отличия от проверенного сильнополевого эталона."""
    _, radius, impact = photon_orbit()
    massive = massive_circular_orbits()
    impact_reference = 3 * sp.sqrt(3)
    impact_coefficient = sp.simplify(2 * impact / radius)
    frequency_reference = 1 / (6 * sp.sqrt(6))
    return {
        "impact": impact_coefficient,
        "impact_relative": sp.simplify(
            impact_coefficient / impact_reference - 1
        ),
        "frequency": sp.simplify(massive["frequency_m_over_c"]),
        "frequency_relative": sp.simplify(
            massive["frequency_m_over_c"] / frequency_reference - 1
        ),
    }


if __name__ == "__main__":
    print("Световая орбита:", photon_orbit())
    print("Граница устойчивых орбит:", massive_circular_orbits())
    print("Отличия от эталона:", reference_differences())
