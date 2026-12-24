"""Сильное сферическое сжатие непосредственно в переменных рабочей Θ."""

import sympy as sp


def canonical_repackaging():
    """Обратимая перегруппировка (s,D,w) для производной части действия."""
    rate = sp.symbols("s", positive=True)
    d_1, d_2, d_3 = sp.symbols("d_1:4", positive=True)
    shift = sp.Matrix(sp.symbols("w_1:4", real=True))
    spatial_inverse = sp.diag(d_1, d_2, d_3) + shift * shift.T
    transport = rate * shift
    propagation = sp.zeros(4)
    propagation[0, 0] = -1 / rate**2
    propagation[0, 1:4] = shift.T / rate
    propagation[1:4, 0] = shift / rate
    propagation[1:4, 1:4] = sp.diag(d_1, d_2, d_3)
    determinant = sp.factor(spatial_inverse.det())
    expected = sp.factor(
        d_1 * d_2 * d_3
        * (1 + shift[0]**2 / d_1
           + shift[1]**2 / d_2 + shift[2]**2 / d_3)
    )
    recovered_shift = sp.simplify(transport / rate)
    recovered_d = sp.simplify(
        spatial_inverse - recovered_shift * recovered_shift.T
    )
    return {
        "rate": rate,
        "d": sp.diag(d_1, d_2, d_3),
        "shift": shift,
        "spatial_inverse": spatial_inverse,
        "transport": transport,
        "propagation": propagation,
        "propagation_determinant": sp.factor(propagation.det()),
        "expected_propagation_determinant": -expected / rate**2,
        "determinant": determinant,
        "expected_determinant": expected,
        "recovered_shift": recovered_shift,
        "recovered_d": recovered_d,
    }


def propagation_measure():
    """Мера, следующая из тензора распространения, в переменных Θ."""
    rate = sp.symbols("s", positive=True)
    determinant_d, chi = sp.symbols("det_D chi", positive=True)
    determinant_f = determinant_d * (1 + chi)
    determinant_p_inverse = -rate**2 / determinant_f
    density_measure = sp.sqrt(-determinant_p_inverse)
    ordinary_time_measure = rate
    return {
        "rate": rate,
        "determinant_d": determinant_d,
        "chi": chi,
        "determinant_f": determinant_f,
        "determinant_p_inverse": determinant_p_inverse,
        "density_measure": density_measure,
        "ordinary_time_measure": ordinary_time_measure,
        "measure_ratio": sp.simplify(
            density_measure / ordinary_time_measure
        ),
    }


def exact_exterior_profile():
    """Точная сферическая внешняя ветвь и приведённый градиентный функционал."""
    radius, scale = sp.symbols("R a", positive=True)
    rate = (radius - scale) / (radius + scale)
    spatial_scale = (1 + scale / radius)**2
    u = sp.log((radius + scale) / (radius - scale))
    coefficient = sp.simplify(sp.sech(u / 2)**4)
    gradient = sp.simplify(sp.diff(u, radius))
    reduced_density = sp.simplify(
        sp.trigsimp((coefficient * gradient**2).rewrite(sp.exp))
    )
    return {
        "radius": radius,
        "scale": scale,
        "rate": rate,
        "spatial_scale": spatial_scale,
        "u": u,
        "coefficient": coefficient,
        "gradient": gradient,
        "reduced_density": reduced_density,
    }


def exterior_reduced_functional():
    """Положительный градиентный функционал снаружи поверхности R_s.

    Это не полная сохраняющаяся энергия нелинейного тензорного действия:
    полные производные и связи в таком отождествлении учитывать нельзя.
    """
    profile = exact_exterior_profile()
    surface, scalar_weight, c, gravitation, mass = sp.symbols(
        "R_s A c G M", positive=True
    )
    radius = profile["radius"]
    density = scalar_weight * c**2 * profile["reduced_density"] / 2
    energy = sp.simplify(sp.integrate(
        4 * sp.pi * radius**2 * density,
        (radius, surface, sp.oo),
    ))
    substitutions = {
        scalar_weight: c**2 / (4 * sp.pi * gravitation),
        profile["scale"]: gravitation * mass / (2 * c**2),
    }
    normalized_functional = sp.simplify(energy.subs(substitutions))
    scale_physical = substitutions[profile["scale"]]
    fraction = sp.simplify(normalized_functional / (mass * c**2))
    boundary_value = sp.simplify(
        normalized_functional.subs(surface, scale_physical)
    )
    return {
        **profile,
        "surface": surface,
        "scalar_weight": scalar_weight,
        "c": c,
        "gravitation": gravitation,
        "mass": mass,
        "density": density,
        "energy": energy,
        "normalized_functional": normalized_functional,
        "scale_physical": scale_physical,
        "fraction": fraction,
        "boundary_value": boundary_value,
    }


def finite_mass_zero_rate_limit():
    """Внешняя ветвь допускает s на поверхности -> 0 при фиксированном M."""
    profile = exact_exterior_profile()
    epsilon = sp.symbols("epsilon", positive=True)
    surface_rate = sp.simplify(profile["rate"].subs(
        profile["radius"], profile["scale"] + epsilon
    ))
    return {
        **profile,
        "epsilon": epsilon,
        "surface_rate": surface_rate,
        "zero_rate_limit": sp.limit(surface_rate, epsilon, 0, dir="+"),
        "leading_ratio": sp.limit(
            surface_rate / epsilon, epsilon, 0, dir="+"
        ),
    }


def radial_causal_bound():
    """Максимальная радиальная скорость относительно удалённого процесса."""
    profile = exact_exterior_profile()
    c, epsilon = sp.symbols("c epsilon", positive=True)
    speed = sp.simplify(
        c * profile["rate"] / profile["spatial_scale"]
    )
    boundary_slope = sp.simplify(sp.limit(
        speed.subs(profile["radius"], profile["scale"] + epsilon) / epsilon,
        epsilon, 0, dir="+",
    ))
    return {
        **profile,
        "c": c,
        "epsilon": epsilon,
        "speed": speed,
        "boundary_slope": boundary_slope,
    }


def massive_surface_speed():
    """Радиальная скорость массивного пакета с сохраняющейся энергией."""
    bound = radial_causal_bound()
    specific_energy = sp.symbols("varepsilon", positive=True)
    speed = sp.simplify(
        -bound["speed"]
        * sp.sqrt(1 - bound["rate"]**2 / specific_energy**2)
    )
    causal_ratio = sp.simplify(-speed / bound["speed"])
    boundary_slope = sp.simplify(sp.limit(
        -speed.subs(
            bound["radius"], bound["scale"] + bound["epsilon"]
        ) / bound["epsilon"],
        bound["epsilon"], 0, dir="+",
    ))
    return {
        **bound,
        "specific_energy": specific_energy,
        "massive_speed": speed,
        "causal_ratio": causal_ratio,
        "massive_boundary_slope": boundary_slope,
    }


def remote_process_duration():
    """Ход удалённого процесса, требуемый для приближения к R=a."""
    bound = radial_causal_bound()
    cutoff, initial = sp.symbols("epsilon_f epsilon_i", positive=True)
    leading_inverse_speed = 1 / (bound["boundary_slope"] * bound["epsilon"])
    time_bound = sp.integrate(
        leading_inverse_speed, (bound["epsilon"], cutoff, initial)
    )
    limit = sp.limit(time_bound, cutoff, 0, dir="+")
    return {
        **bound,
        "cutoff": cutoff,
        "initial": initial,
        "time_bound": time_bound,
        "limit": limit,
    }


def material_surface_action():
    """Действие резкой массивной поверхности из её часов и предельной скорости."""
    profile = exact_exterior_profile()
    mass, c, velocity = sp.symbols("m c v", positive=True)
    rate = profile["rate"]
    refractive_index = profile["spatial_scale"] / rate
    kinetic_root = sp.sqrt(1-refractive_index**2*velocity**2/c**2)
    lagrangian = -mass*c**2*rate*kinetic_root
    momentum = sp.diff(lagrangian, velocity)
    energy = sp.simplify(momentum*velocity-lagrangian)
    specific_energy = sp.symbols("varepsilon", positive=True)
    inward_speed = -c/refractive_index*sp.sqrt(
        1-rate**2/specific_energy**2
    )
    surface_clock_rate = sp.simplify(sp.refine(
        rate*kinetic_root.subs(velocity, inward_speed),
        sp.Q.gt(profile["radius"], profile["scale"]),
    ))
    return {
        **profile,
        "mass": mass,
        "c": c,
        "velocity": velocity,
        "refractive_index": refractive_index,
        "kinetic_root": kinetic_root,
        "lagrangian": lagrangian,
        "momentum": momentum,
        "energy": energy,
        "specific_energy": specific_energy,
        "inward_speed": inward_speed,
        "surface_clock_rate": surface_clock_rate,
    }


def integrate_material_surface(
    scale=1.0, initial_radius=4.0, specific_energy=1.0,
    end=60.0, samples=301,
):
    """Траектория резкой поверхности в заданной внешней ветви."""
    import numpy as np
    from scipy.integrate import solve_ivp

    if (min(scale, specific_energy, end) <= 0 or initial_radius <= scale
            or samples < 3):
        raise ValueError("Неверны параметры траектории поверхности")

    def values(radius):
        q = scale/radius
        rate = (1-q)/(1+q)
        refractive_index = (1+q)**3/(1-q)
        root = np.sqrt(max(0.0, 1-rate**2/specific_energy**2))
        speed = -root/refractive_index
        clock_rate = rate**2/specific_energy
        return rate, speed, clock_rate

    def equation(_, radius):
        return [values(radius[0])[1]]

    solution = solve_ivp(
        equation, (0, end), [initial_radius],
        rtol=2e-11, atol=2e-13, dense_output=True, max_step=0.1*scale,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    times = np.linspace(0, end, samples)
    radii = solution.sol(times)[0]
    gaps = radii-scale
    rates, speeds, clock_rates = map(np.asarray, zip(*map(values, radii)))
    late = gaps < 0.2*scale
    slope, intercept = np.polyfit(times[late], np.log(gaps[late]), 1)
    return {
        "times": times,
        "radii": radii,
        "gaps": gaps,
        "rates": rates,
        "speeds": speeds,
        "surface_clock_rates": clock_rates,
        "decay_time": float(-1/slope),
        "decay_amplitude": float(np.exp(intercept)),
        "predicted_decay_time": float(8*scale),
    }
