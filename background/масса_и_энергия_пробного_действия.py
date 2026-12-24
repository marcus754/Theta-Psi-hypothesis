"""Сопоставление дальнего заряда и полной энергии статической пробы Θ–Ψ.

Документ с физическим смыслом: docs/01_основы/причинное_отражение.md.
Функция только собирает аналитические тождества; проба отвергнута.
"""

import sympy as sp


def static_mass_energy_gap():
    """Получить несовпадение внешней массы с энергией Θ и источника."""
    source, clock, c = sp.symbols("J u c", positive=True, finite=True)
    external_mass = source/c**2
    theta_energy = clock*source/2
    total_energy = source+theta_energy
    return {
        "external_mass_density": external_mass,
        "theta_energy_density_after_integration": theta_energy,
        "total_energy_density_after_integration": total_energy,
        "mass_energy_gap": sp.simplify(
            total_energy/c**2-external_mass
        ),
    }


def point_source_profile():
    """Найти конечный центральный ход и разрыв масс в точечной пробе."""
    radius, scale, gravity, bare_mass, c = sp.symbols(
        "r ell G m c", positive=True, finite=True,
    )
    central_clock = sp.LambertW(gravity*bare_mass/(c**2*scale))
    external_mass = bare_mass*sp.exp(-central_clock)
    profile = gravity*external_mass*(1-sp.exp(-radius/scale))/(
        c**2*radius
    )
    laplacian = sp.diff(profile, radius, 2)+2*sp.diff(
        profile, radius
    )/radius
    bilaplacian = sp.diff(laplacian, radius, 2)+2*sp.diff(
        laplacian, radius
    )/radius
    theta_energy = external_mass*c**2*central_clock/2
    total_energy = external_mass*c**2+theta_energy
    return {
        "central_clock": central_clock,
        "central_consistency": sp.simplify(
            central_clock*sp.exp(central_clock)
            -gravity*bare_mass/(c**2*scale)
        ),
        "profile": profile,
        "central_profile_residual": sp.simplify(
            sp.limit(profile, radius, 0, dir="+")-central_clock
        ),
        "vacuum_equation_residual": sp.simplify(
            -laplacian+scale**2*bilaplacian
        ),
        "external_mass": external_mass,
        "theta_energy": theta_energy,
        "total_energy": total_energy,
        "mass_energy_gap": sp.simplify(
            total_energy/c**2-external_mass
        ),
    }
