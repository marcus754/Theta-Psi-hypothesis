"""Причинная оценка на эталонной внешней ветви при постоянной массе.

Для s ~ зазор**alpha и B ~ s**b общая степень предельной скорости
равна alpha*b/2. Ниже проверяется эталонный случай alpha=1, b=2.
"""

import numpy as np
import sympy as sp


def symbolic_result():
    radius, boundary, light = sp.symbols("R a c", positive=True, finite=True)
    f = 1+boundary/radius
    p = 1-boundary/radius
    rate = sp.factor(p/f)
    refraction = sp.factor(f**3/p)
    signal_speed = sp.factor(light/refraction)
    gap = radius-boundary
    speed_per_gap = sp.factor(signal_speed/gap)
    primitive = (
        radius-4*boundary*sp.log(radius)
        +8*boundary*sp.log(gap)+boundary**2/radius
    )/light
    chi = sp.log(f/p)
    return {
        "f": f,
        "p": p,
        "rate": rate,
        "refraction": refraction,
        "signal_speed": signal_speed,
        "speed_per_gap": speed_per_gap,
        "boundary_coefficient": sp.limit(
            speed_per_gap, radius, boundary, dir="+",
        ),
        "global_critical_radius": sp.solve(
            sp.diff(speed_per_gap, radius), radius,
        ),
        "global_coefficient": sp.simplify(
            speed_per_gap.subs(radius, 2*boundary),
        ),
        "travel_primitive": primitive,
        "primitive_residual": sp.simplify(
            sp.diff(primitive, radius)-1/signal_speed,
        ),
        "chi": chi,
        "chi_boundary": sp.limit(chi, radius, boundary, dir="+"),
        "symbols": {"R": radius, "a": boundary, "c": light},
    }


def causal_gap_lower_bound(initial_gap, elapsed, boundary, light_speed):
    """Глобальная нижняя граница зазора для любого причинного движения."""
    if min(initial_gap, boundary, light_speed) <= 0.0 or elapsed < 0.0:
        raise ValueError("Зазор, масштаб и скорость должны быть положительны")
    coefficient = 4.0*light_speed/(27.0*boundary)
    return initial_gap*np.exp(-coefficient*elapsed)


def static_exterior_energy_result():
    """Энергия внешнего градиента в условном статическом действии Θ."""
    radius, surface, mass, light, gravity = sp.symbols(
        "R R_surface M c G", positive=True, finite=True,
    )
    boundary = gravity*mass/(2*light**2)
    rate = (radius-boundary)/(radius+boundary)
    kappa = 4*light**4/(sp.pi*gravity)
    coefficient = kappa/(1+rate)**4
    density = sp.factor(coefficient*sp.diff(rate, radius)**2/2)
    exterior_energy = sp.factor(
        4*sp.pi*sp.integrate(radius**2*density, (radius, surface, sp.oo))
    )
    surface_rate = (surface-boundary)/(surface+boundary)
    energy_by_rate = mass*light**2*(1-surface_rate)/(1+surface_rate)
    return {
        "gradient_density": density,
        "exterior_energy": exterior_energy,
        "surface_rate_residual": sp.simplify(exterior_energy-energy_by_rate),
        "boundary_limit": sp.simplify(exterior_energy.subs(surface, boundary)),
        "symbols": {"R": radius, "R_surface": surface, "M": mass},
    }


def phase_fluid_surface_result():
    """Скорость границы эталона при R>2GM/c² и 0≤beta<1."""
    radius, mass, light, gravity, beta = sp.symbols(
        "R M c G beta", positive=True, finite=True,
    )
    gravitational_radius = 2*gravity*mass/light**2
    gap = radius-gravitational_radius
    lapse_over_radial_scale = 1-gravitational_radius/radius
    surface_speed = -light*lapse_over_radial_scale*beta
    chi_rate = sp.factor(
        -sp.diff(sp.log(lapse_over_radial_scale)/2, radius)*surface_speed
    )
    observed_rate = sp.sqrt(lapse_over_radial_scale)*sp.sqrt(1-beta**2)
    proper_time_per_gap = sp.simplify(-observed_rate/surface_speed)
    proper_radius_speed = sp.simplify(-surface_speed/observed_rate)
    velocity_power = sp.Symbol("m", positive=True, finite=True)
    return {
        "surface_speed": surface_speed,
        "gap_rate_per_gap": sp.factor(surface_speed/gap),
        "chi_rate": chi_rate,
        "observed_rate": observed_rate,
        "proper_time_per_gap": proper_time_per_gap,
        "proper_radius_speed": proper_radius_speed,
        "proper_time_power_if_beta_scales_as_rate_power":
            (velocity_power+1)/2,
        "positive_gap_lower_bound_rate": light/gravitational_radius,
        "symbols": {
            "R": radius, "M": mass, "c": light, "beta": beta,
            "m": velocity_power,
        },
    }


def outgoing_ray_delay_result():
    """Внешний луч конечной задержки и пример внутреннего запирания."""
    gravitational_radius, emission_radius, observer_radius = sp.symbols(
        "r_g R_e R_o", positive=True, finite=True,
    )
    light, emission_time, speed, decay = sp.symbols(
        "c t_e v_0 kappa", positive=True, finite=True,
    )
    f, p, beta = sp.symbols("f p beta", positive=True, finite=True)
    transfer = sp.Symbol("w", real=True, finite=True)
    lapse = 1-gravitational_radius/observer_radius
    delay = (
        observer_radius-emission_radius
        +gravitational_radius*sp.log(
            (observer_radius-gravitational_radius)
            /(emission_radius-gravitational_radius)
        )
    )/light
    remaining_distance = speed*sp.exp(-decay*emission_time)/decay
    outward_characteristic = -transfer+light*p/f**3
    inward_surface_speed = -transfer-light*p*beta/f**3
    return {
        "exterior_delay": delay,
        "ray_equation_residual": sp.simplify(
            sp.diff(delay, observer_radius)-1/(light*lapse)
        ),
        "exponentially_slowing_interior_max_distance": remaining_distance,
        "outward_characteristic": outward_characteristic,
        "inward_surface_speed": inward_surface_speed,
        "boundary_relative_speed": sp.factor(
            outward_characteristic-inward_surface_speed
        ),
        "symbols": {
            "r_g": gravitational_radius,
            "R_e": emission_radius,
            "R_o": observer_radius,
            "c": light,
            "t_e": emission_time,
            "v_0": speed,
            "kappa": decay,
            "f": f,
            "p": p,
            "beta": beta,
            "w": transfer,
        },
    }


def outgoing_areal_rate_result():
    """Разделить местный ход и изменение площадного радиуса вдоль луча."""
    time, radius = sp.symbols("t r", real=True, finite=True)
    light = sp.Symbol("c", positive=True, finite=True)
    f = sp.Function("f")(time, radius)
    p = sp.Function("p")(time, radius)
    transfer = sp.Function("w")(time, radius)
    rate = p/f
    area_radius = radius*f**2
    outward_characteristic = -transfer+light*p/f**3
    normal_area_speed = (
        sp.diff(area_radius, time)-transfer*sp.diff(area_radius, radius)
    )/rate
    radial_area_gradient = sp.diff(area_radius, radius)/f**2
    along_outward_ray = (
        sp.diff(area_radius, time)
        +outward_characteristic*sp.diff(area_radius, radius)
    )
    benchmark_compactness = 1+normal_area_speed**2/light**2-radial_area_gradient**2
    normal_speed_symbol, gradient_symbol = sp.symbols(
        "U Gamma", real=True, finite=True,
    )
    local_compactness = 1+normal_speed_symbol**2/light**2-gradient_symbol**2
    return {
        "area_radius": area_radius,
        "normal_area_speed": normal_area_speed,
        "radial_area_gradient": radial_area_gradient,
        "outward_area_rate": along_outward_ray,
        "benchmark_compactness": benchmark_compactness,
        "compactness_at_outward_stall": sp.simplify(
            local_compactness.subs(normal_speed_symbol, -light*gradient_symbol)
        ),
        "identity_residual": sp.simplify(
            along_outward_ray-rate*(
                normal_area_speed+light*radial_area_gradient
            )
        ),
    }


def material_particle_label_result():
    """Следствия сохранения фазового тока для метки слоя q."""
    radius, density = sp.symbols("r D", positive=True, finite=True)
    velocity = sp.symbols("u", real=True, finite=True)
    label_radius = 4*sp.pi*radius**2*density
    label_time = -label_radius*velocity
    return {
        "label_radius_derivative": label_radius,
        "label_time_derivative": label_time,
        "material_radius_speed": sp.factor(-label_time/label_radius),
        "radius_label_derivative": 1/label_radius,
        "symbols": {"r": radius, "D": density, "u": velocity},
    }


def nonlinear_vacuum_mass_result():
    """Проверить массу и оставшуюся временную свободу вакуумных связей."""
    time, radius = sp.symbols("t R", positive=True, finite=True)
    f = sp.Function("f")(time, radius)
    p = sp.Function("p")(time, radius)
    transfer = sp.Function("w")(time, radius)

    def transported(value):
        return sp.diff(value, time)-transfer*sp.diff(value, radius)

    expansion = transported(f)/f
    radial_rate = 2*expansion-transfer/radius
    volume_rate = (
        6*expansion-transfer/radius-2*sp.diff(transfer, radius)
    )
    density = radius**2*(
        -f**7/p*radial_rate*volume_rate
        +4*sp.diff(f, radius)*sp.diff(p, radius)
    )

    def equation(field):
        return sp.factor(
            sp.diff(density, field)
            -sp.diff(sp.diff(density, sp.diff(field, time)), time)
            -sp.diff(sp.diff(density, sp.diff(field, radius)), radius)
        )

    energy_equation = equation(p)
    transfer_equation = equation(transfer)
    tempo_equation = equation(f)
    area_radius = radius*f**2
    area_speed = f/p*transported(area_radius)
    area_gradient = sp.diff(area_radius, radius)/f**2
    mass_length = sp.factor(
        area_radius/2*(1+area_speed**2-area_gradient**2),
    )
    energy_multiplier = (2*radius*sp.diff(f, radius)+f)/2
    transfer_multiplier = (
        2*radius*transfer*sp.diff(f, radius)
        -2*radius*sp.diff(f, time)+f*transfer
    )/(2*p)
    mass_identity = sp.factor(
        sp.diff(mass_length, radius)
        -energy_multiplier*energy_equation
        -transfer_multiplier*transfer_equation
    )

    zero_transfer = {
        transfer: 0,
        sp.diff(transfer, radius): 0,
        sp.diff(transfer, time): 0,
        sp.diff(transfer, radius, 2): 0,
        sp.diff(transfer, time, radius): 0,
    }
    stationary_f = {
        **zero_transfer,
        sp.diff(f, time): 0,
        sp.diff(f, time, 2): 0,
        sp.diff(f, time, radius): 0,
    }
    return {
        "mass_length": mass_length,
        "mass_identity": mass_identity,
        "zero_transfer_constraint": sp.factor(
            transfer_equation.subs(zero_transfer),
        ),
        "static_f_equation": sp.factor(
            energy_equation.subs(stationary_f),
        ),
        "static_p_equation": sp.factor(
            tempo_equation.subs(stationary_f),
        ),
        "symbols": {"t": time, "R": radius, "f": f, "p": p},
    }


def missing_directional_benchmark():
    """Сравнить две пространственные проверки ОТО для внешнего семейства."""
    radius = sp.Symbol("R", positive=True, finite=True)
    mass_charge, time_charge = sp.symbols(
        "a b", real=True, finite=True,
    )
    f = 1+mass_charge/radius
    p = 1+time_charge/radius
    clock = p/f
    f_r = sp.diff(f, radius)
    f_rr = sp.diff(f, radius, 2)
    clock_r = sp.diff(clock, radius)
    clock_rr = sp.diff(clock, radius, 2)
    laplacian_f = f_rr+2*f_r/radius

    # Только проверочный язык ОТО: два направления его статического
    # вакуумного уравнения, записанные через f и ход часов p/f.
    radial_curvature = (
        -2*f_rr/f+6*f_r**2/f**2
        -2*laplacian_f/f-2*f_r**2/f**2
    )
    tangential_curvature = (
        -2*f_r/(radius*f)
        -2*laplacian_f/f-2*f_r**2/f**2
    )
    radial_clock_response = clock_rr-2*f_r*clock_r/f
    tangential_clock_response = clock_r/radius+2*f_r*clock_r/f
    radial_residual = sp.factor(
        radial_curvature-radial_clock_response/clock,
    )
    tangential_residual = sp.factor(
        tangential_curvature-tangential_clock_response/clock,
    )
    return {
        "radial_residual": radial_residual,
        "tangential_residual": tangential_residual,
        "trace_residual": sp.factor(
            radial_residual+2*tangential_residual,
        ),
        "physical_branch": sp.simplify(
            tangential_residual.subs(time_charge, -mass_charge),
        ),
        "symbols": {
            "R": radius, "a": mass_charge, "b": time_charge,
        },
    }


if __name__ == "__main__":
    print(symbolic_result())
    print(nonlinear_vacuum_mass_result())
