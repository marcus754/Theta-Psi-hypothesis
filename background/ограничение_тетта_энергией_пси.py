"""Скалярная проба Θ без собственной энергии.

Физический смысл и условия: docs/01_основы/причинное_отражение.md.
"""

import sympy as sp


def bounded_response_kernel():
    """Проверить зелёную функцию и предел конечного источника."""
    radius, scale, gravity, c, total_energy = sp.symbols(
        "r ell G c E", positive=True, finite=True,
    )
    kernel = (1-sp.exp(-radius/scale))/(4*sp.pi*radius)
    laplacian = sp.diff(kernel, radius, 2)+2*sp.diff(
        kernel, radius
    )/radius
    bilaplacian = sp.diff(laplacian, radius, 2)+2*sp.diff(
        laplacian, radius
    )/radius
    coupling = 4*sp.pi*gravity/c**4
    return {
        "kernel": kernel,
        "kernel_center": sp.limit(kernel, radius, 0, dir="+"),
        "vacuum_operator_residual": sp.simplify(
            -laplacian+scale**2*bilaplacian
        ),
        "clock_upper_bound": sp.simplify(
            coupling*total_energy/(4*sp.pi*scale)
        ),
        "clock_rate_lower_bound": sp.exp(
            -gravity*total_energy/(c**4*scale)
        ),
        "far_mass_coefficient": sp.simplify(
            coupling*total_energy/(4*sp.pi)
        ),
    }


def constraint_energy_identity():
    """На связи гамильтониан содержит только энергию Ψ."""
    matter_energy, clock_equation, multiplier = sp.symbols(
        "h C lambda", real=True,
    )
    hamiltonian = matter_energy+multiplier*clock_equation
    return {
        "hamiltonian": hamiltonian,
        "on_constraint": hamiltonian.subs(clock_equation, 0),
        "constraint_variation": sp.diff(hamiltonian, multiplier),
    }


def weak_clock_double_counting():
    """Множитель связи второй раз меняет слабый ход Ψ."""
    clock, rest_energy, coupling, multiplier = sp.symbols(
        "u h0 gamma lambda", real=True,
    )
    matter_energy = sp.exp(-clock)*rest_energy
    hamiltonian_coefficient = 1-coupling*multiplier
    effective_rate = hamiltonian_coefficient*sp.exp(-clock)
    return {
        "matter_clock_derivative": sp.diff(matter_energy, clock),
        "canonical_rate": effective_rate,
        "weak_multiplier_rate": sp.series(
            effective_rate.subs(multiplier, clock/coupling),
            clock, 0, 3,
        ),
        "leading_coefficient": sp.diff(
            effective_rate.subs(multiplier, clock/coupling),
            clock,
        ).subs(clock, 0),
    }


def symmetric_interaction_reciprocity():
    """Пара Ψ даёт один слабый ход, но не точный экспоненциальный."""
    left, right, coupling, kernel = sp.symbols(
        "h_x h_y a W", real=True,
    )
    clock_left = coupling*kernel*right
    clock_right = coupling*kernel*left
    pair_energy = left+right-coupling*kernel*left*right
    exact_mixed_left = -coupling*kernel*sp.exp(-clock_left)
    exact_mixed_right = -coupling*kernel*sp.exp(-clock_right)
    return {
        "pair_energy": pair_energy,
        "left_rate": sp.diff(pair_energy, left),
        "right_rate": sp.diff(pair_energy, right),
        "weak_mixed_symmetry": sp.simplify(
            sp.diff(pair_energy, left, right)
            -sp.diff(pair_energy, right, left)
        ),
        "exact_exponential_symmetry_gap": sp.simplify(
            exact_mixed_left-exact_mixed_right
        ),
    }


def nonlinear_two_cell_reciprocity():
    """Нелинейный источник восстанавливает взаимность и выявляет массу."""
    left, right, clock_left, clock_right = sp.symbols(
        "rho_x rho_y u_x u_y", real=True,
    )
    diagonal, coupling, gravity = sp.symbols(
        "k0 k1 gamma", positive=True,
    )
    rates = sp.diag(sp.exp(-clock_left), sp.exp(-clock_right))
    source = sp.Matrix([
        left*sp.exp(-clock_left), right*sp.exp(-clock_right),
    ])
    field_operator = sp.Matrix([
        [diagonal, -coupling], [-coupling, diagonal],
    ])
    linearized_operator = field_operator+gravity*sp.diag(*source)
    clock_response = gravity*linearized_operator.inv()*rates
    rate_response = -rates*clock_response
    interaction = (
        sp.Matrix([clock_left, clock_right]).T*source
    )[0]/2
    return {
        "rate_response_asymmetry": sp.simplify(
            rate_response[0, 1]-rate_response[1, 0]
        ),
        "interaction_energy": interaction,
        "total_energy_on_constraint": sum(source)+interaction,
        "far_mass_energy_gap": interaction,
    }


def mass_matching_stationary_identity():
    """Стационарное уравнение связывает полную энергию с дальним потоком."""
    gamma, flux, weighted_flux = sp.symbols(
        "gamma U S", positive=True,
    )
    # Интеграл K(1-exp(-u)) равен U для регулярного хвоста u~A/r.
    source_energy = (weighted_flux+flux)/(2*gamma)
    interaction_energy = (flux-weighted_flux)/(2*gamma)
    total_energy = sp.simplify(source_energy+interaction_energy)
    return {
        "source_energy": source_energy,
        "interaction_energy": interaction_energy,
        "total_energy": total_energy,
        "far_field_energy": flux/gamma,
        "mass_identity_residual": sp.simplify(
            total_energy-flux/gamma
        ),
    }


def unregularized_shell_limit():
    """Внешняя сферическая оболочка для предела K=-Δ."""
    gravity, energy, c, radius = sp.symbols(
        "G E c R", positive=True,
    )
    critical_radius = gravity*energy/(2*c**4)
    surface_rate_root = 1-critical_radius/radius
    bare_energy = energy/surface_rate_root
    return {
        "critical_radius": critical_radius,
        "surface_rate": surface_rate_root**2,
        "bare_energy": bare_energy,
        "bare_energy_as_radius_approaches_limit": sp.limit(
            bare_energy, radius, critical_radius, dir="+"
        ),
    }


def unregularized_surface_ray():
    """Задержка поверхностного луча во внешнем открытом конусе."""
    radius, emission, observer, boundary, light = sp.symbols(
        "r R_e R_o a c", positive=True,
    )
    rate = (1-boundary/radius)**2
    outward_speed = light*rate
    primitive = (
        radius+2*boundary*sp.log(radius-boundary)
        -boundary**2/(radius-boundary)
    )/light
    travel_time = (
        observer-emission
        +2*boundary*sp.log(
            (observer-boundary)/(emission-boundary)
        )
        +boundary**2*(
            1/(emission-boundary)-1/(observer-boundary)
        )
    )/light
    return {
        "outward_speed": outward_speed,
        "travel_primitive": primitive,
        "primitive_residual": sp.simplify(
            sp.diff(primitive, radius)-1/outward_speed
        ),
        "travel_time": travel_time,
    }
