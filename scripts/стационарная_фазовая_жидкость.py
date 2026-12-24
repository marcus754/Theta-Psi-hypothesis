"""Сферическая фазовая жидкость: гидростатический эталон для Θ–Ψ.

Уравнения гидростатики здесь служат известным численным эталоном. Они не
задают природу Θ. Вещество задано фазой Ψ и баротропным уравнением состояния
с показателем 2; его поверхность определяется условием h=m.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class Star:
    radius: np.ndarray
    geometric_mass: np.ndarray
    chemical_potential: np.ndarray
    particle_number: np.ndarray
    pressure: np.ndarray
    energy_density: np.ndarray
    number_density: np.ndarray
    lapse: np.ndarray
    radial_scale: np.ndarray
    surface_radius: float
    surface_mass: float
    compactness: float
    frequency_at_infinity: float


def equation_of_state(chemical_potential, rest_mass=1.0, stiffness=1.0):
    """Возвращает n, P, ε и квадрат скорости звука при h >= m."""
    h = np.asarray(chemical_potential, dtype=float)
    excess = np.maximum(h-rest_mass, 0.0)
    density = excess/(2.0*stiffness)
    pressure = excess**2/(4.0*stiffness)
    energy = excess*(h+rest_mass)/(4.0*stiffness)
    sound_speed_squared = np.divide(
        excess, h, out=np.zeros_like(h), where=h > 0.0,
    )
    return density, pressure, energy, sound_speed_squared


def solve_star(
    central_potential,
    rest_mass=1.0,
    stiffness=1.0,
    gravitation=1.0,
    maximum_radius=None,
    samples=600,
    rtol=2e-10,
    atol=2e-12,
):
    """Решает эталонную статическую задачу до поверхности h=m."""
    if central_potential <= rest_mass:
        raise ValueError("В центре требуется h > m")
    if min(rest_mass, stiffness, gravitation) <= 0.0:
        raise ValueError("m, K и G должны быть положительны")

    scale = np.sqrt(stiffness/gravitation)
    outer = maximum_radius or 100.0*scale
    start = 1e-7*scale
    n_c, p_c, e_c, _ = equation_of_state(
        central_potential, rest_mass, stiffness,
    )
    mass_start = 4.0*np.pi*gravitation*e_c*start**3/3.0
    number_start = 4.0*np.pi*n_c*start**3/3.0
    curvature = 4.0*np.pi*gravitation*(e_c/3.0+p_c)
    h_start = central_potential*(1.0-0.5*curvature*start**2)

    def right_hand_side(radius, state):
        mass, h, _ = state
        n, pressure, energy, _ = equation_of_state(
            h, rest_mass, stiffness,
        )
        gap = radius-2.0*mass
        if gap <= 0.0:
            raise RuntimeError("Эталон достиг поверхности 2M/R=1")
        pull = (mass+4.0*np.pi*gravitation*radius**3*pressure)
        dh = -h*pull/(radius*gap)
        dm = 4.0*np.pi*gravitation*radius**2*energy
        dnumber = 4.0*np.pi*radius**2*n/np.sqrt(1.0-2.0*mass/radius)
        return dm, dh, dnumber

    def surface(_, state):
        return state[1]-rest_mass

    surface.terminal = True
    surface.direction = -1
    solution = solve_ivp(
        right_hand_side,
        (start, outer),
        (mass_start, h_start, number_start),
        events=surface,
        dense_output=True,
        rtol=rtol,
        atol=atol,
        max_step=min(outer/1000.0, scale/200.0),
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    if not solution.t_events[0].size:
        raise RuntimeError("Поверхность h=m не найдена")

    surface_radius = float(solution.t_events[0][0])
    radii = np.linspace(start, surface_radius, samples)
    mass, h, number = solution.sol(radii)
    h[-1] = rest_mass
    n, pressure, energy, _ = equation_of_state(h, rest_mass, stiffness)
    surface_mass = float(mass[-1])
    compactness = 2.0*surface_mass/surface_radius
    surface_lapse = np.sqrt(1.0-compactness)
    frequency = rest_mass*surface_lapse
    lapse = frequency/h
    radial_scale = 1.0/np.sqrt(1.0-2.0*mass/radii)
    return Star(
        radii, mass, h, number, pressure, energy, n, lapse,
        radial_scale, surface_radius, surface_mass, compactness, frequency,
    )


def sequence(central_potentials, **parameters):
    """Строит последовательность звезд по центральному значению h."""
    stars = [solve_star(value, **parameters) for value in central_potentials]
    return {
        "central_potential": np.asarray(central_potentials, dtype=float),
        "radius": np.asarray([star.surface_radius for star in stars]),
        "mass": np.asarray([star.surface_mass for star in stars]),
        "compactness": np.asarray([star.compactness for star in stars]),
        "particle_number": np.asarray([
            star.particle_number[-1] for star in stars
        ]),
        "central_lapse": np.asarray([star.lapse[0] for star in stars]),
    }


def find_extremum(quantity, bounds, **parameters):
    """Уточняет максимум массы или компактности на заданном промежутке h_c."""
    attributes = {"mass": "surface_mass", "compactness": "compactness"}
    if quantity not in attributes:
        raise ValueError("Допустимы только mass и compactness")
    search_parameters = dict(parameters)
    search_parameters["samples"] = 80

    def objective(central_potential):
        star = solve_star(central_potential, **search_parameters)
        return -getattr(star, attributes[quantity])

    result = minimize_scalar(
        objective, bounds=bounds, method="bounded", options={"xatol": 1e-8},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, solve_star(result.x, **parameters)


if __name__ == "__main__":
    for name, quantity, bounds in (
        ("наибольшая масса", "mass", (1.2, 2.2)),
        ("наибольшая компактность", "compactness", (1.5, 5.0)),
    ):
        central, star = find_extremum(quantity, bounds)
        print(
            name,
            "h_c=", central,
            "R=", star.surface_radius,
            "GM=", star.surface_mass,
            "2GM/R=", star.compactness,
            "alpha_c=", star.lapse[0],
        )
