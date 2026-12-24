"""Лучи в полном профиле самосвязанного скалярного источника."""

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq, minimize_scalar

from сильный_скалярный_источник import solve_sequence


def turning_profile():
    """Профиль состояния вблизи первого максимума массы."""
    amplitudes = np.arange(0.1, 0.701, 0.05)
    return solve_sequence(
        amplitudes, radius=50.0, points=1300, tolerance=3e-6,
        include_profiles=True,
    )[-1]


def optical_functions(state):
    """Вернуть u, u' и B=R exp(2u) с продолжением дальнего хвоста."""
    radius = state["radius_grid"]
    u_profile = state["u_profile"]
    u_derivative = state["u_derivative"]
    mass = state["mass"]
    interpolation = CubicHermiteSpline(radius, u_profile, u_derivative)

    def u(value):
        if value <= radius[-1]:
            return float(interpolation(value))
        return mass / value

    def u_r(value):
        if value <= radius[-1]:
            return float(interpolation(value, 1))
        return -mass / value**2

    def impact_function(value):
        return value * np.exp(2 * u(value))

    return u, u_r, impact_function


def deflection_angle(state, impact_over_mass):
    """Угол отклонения проходящего луча в радианах."""
    _, u_r, impact_function = optical_functions(state)
    mass = state["mass"]
    impact = impact_over_mass * mass
    outer = max(state["radius_grid"][-1], 2 * impact + mass)
    turning_radius = brentq(
        lambda value: impact_function(value) - impact,
        1e-10, outer,
    )

    def integrand(parameter):
        if parameter == 0:
            derivative = np.exp(2 * optical_functions(state)[0](turning_radius)) * (
                1 + 2 * turning_radius * u_r(turning_radius)
            )
            return np.sqrt(2 * impact / (derivative * turning_radius))
        radius = turning_radius / (1 - parameter**2)
        radius_derivative = 2 * turning_radius * parameter / (1 - parameter**2) ** 2
        denominator_squared = impact_function(radius) ** 2 - impact**2
        denominator = np.sqrt(max(denominator_squared, 1e-28))
        return impact * radius_derivative / (radius * denominator)

    half_angle = quad(
        integrand, 0, 1, epsabs=2e-6, epsrel=2e-6, limit=300
    )[0]
    return {
        "impact_over_mass": float(impact_over_mass),
        "turning_radius_over_mass": float(turning_radius / mass),
        "deflection": float(2 * half_angle - np.pi),
    }


def maximum_deflection(state):
    """Найти максимальное отклонение среди проходящих лучей."""
    result = minimize_scalar(
        lambda impact: -deflection_angle(state, impact)["deflection"],
        bounds=(0.2, 12.0), method="bounded", options={"xatol": 2e-4},
    )
    ray = deflection_angle(state, result.x)
    ray["deflection_degrees"] = float(np.degrees(ray["deflection"]))
    return ray


if __name__ == "__main__":
    profile = turning_profile()
    print("Минимум условия световой орбиты:",
          profile["min_light_orbit_condition"])
    print("Максимальное отклонение:", maximum_deflection(profile))
    for value in (1, 3, 5, 10, 20):
        print("Луч", value, deflection_angle(profile, value))
