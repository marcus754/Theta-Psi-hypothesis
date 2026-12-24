"""Сферическое совместное действие в области соответствия ОТО.

Это проверяемый представитель известных сферических уравнений, записанный
через темп, перенос и Ψ. Он не задаёт сильнополевое продолжение гипотезы.
"""

import sympy as sp


def symbols():
    positive = dict(positive=True, finite=True)
    f, p, rho, c, gravitation, mu = sp.symbols(
        "f p rho c G mu", **positive,
    )
    real_names = "w f_t f_r p_t p_r w_t w_r rho_t rho_r phi_t phi_r"
    values = sp.symbols(real_names, real=True, finite=True)
    return (f, p, rho, c, gravitation, mu, *values)


def derive():
    (
        f, p, rho, c, gravitation, mu,
        w, f_t, f_r, p_t, p_r, w_t, w_r,
        rho_t, rho_r, phi_t, phi_r,
    ) = symbols()
    transported_f = f_t-w*f_r
    expansion = transported_f/f
    radial_rate = 2*expansion-w/radius_symbol()
    volume_rate = 6*expansion-w/radius_symbol()-2*w_r

    theta_kinetic = (
        -c**2/(8*sp.pi*gravitation)
        *f**7/p*radial_rate*volume_rate
    )
    theta_spatial = c**4/(2*sp.pi*gravitation)*f_r*p_r

    transported_rho = rho_t-w*rho_r
    transported_phi = phi_t-w*phi_r
    matter_time = f**7/p*(
        transported_rho**2+rho**2*transported_phi**2
    )
    matter_spatial = -p*f*c**2*(rho_r**2+rho**2*phi_r**2)
    matter_mass = -p*f**5*mu**2*rho**2
    matter = matter_time+matter_spatial+matter_mass
    total = theta_kinetic+theta_spatial+matter

    theta_hessian = sp.hessian(theta_kinetic, (f_t, p_t, w_t))
    momenta = {
        "f": sp.diff(total, f_t),
        "p": sp.diff(total, p_t),
        "w": sp.diff(total, w_t),
    }
    matter_sources = {
        "p": sp.factor(sp.diff(matter, p)),
        "w": sp.factor(sp.diff(matter, w)),
    }
    return {
        "theta_kinetic": sp.factor(theta_kinetic),
        "theta_spatial": theta_spatial,
        "matter": sp.factor(matter),
        "total": total,
        "theta_hessian": theta_hessian,
        "theta_hessian_rank": theta_hessian.rank(),
        "momenta": momenta,
        "matter_sources": matter_sources,
        "symbols": {
            "f": f, "p": p, "rho": rho, "c": c,
            "G": gravitation, "mu": mu, "w": w,
            "f_t": f_t, "f_r": f_r, "p_t": p_t, "p_r": p_r,
            "w_t": w_t, "w_r": w_r,
            "rho_t": rho_t, "rho_r": rho_r,
            "phi_t": phi_t, "phi_r": phi_r,
        },
    }


def radius_symbol():
    return sp.Symbol("r", positive=True, finite=True)


def linear_vacuum_equations():
    """Линеаризованные уравнения связей около удалённого вакуума."""
    time = sp.Symbol("t", real=True)
    radius = radius_symbol()
    c, gravitation = sp.symbols("c G", positive=True)
    temporal = c**2/(8*sp.pi*gravitation)
    spatial = c**4/(2*sp.pi*gravitation)
    u = sp.Function("u")(time, radius)
    v = sp.Function("v")(time, radius)
    shift = sp.Function("w")(time, radius)
    u_t = sp.diff(u, time)
    quadratic = radius**2*(
        -temporal*(2*u_t-shift/radius)
        *(6*u_t-shift/radius-2*sp.diff(shift, radius))
        +spatial*sp.diff(u, radius)*sp.diff(v, radius)
    )

    def equation(field):
        return sp.factor(
            sp.diff(quadratic, field)
            -sp.diff(sp.diff(quadratic, sp.diff(field, time)), time)
            -sp.diff(sp.diff(quadratic, sp.diff(field, radius)), radius)
        )

    return {
        "tempo": equation(u),
        "energy_constraint": equation(v),
        "momentum_constraint": equation(shift),
        "fields": (u, v, shift),
        "time": time,
        "radius": radius,
        "temporal_coefficient": temporal,
        "spatial_coefficient": spatial,
    }


def kinetic_structure_from_transfer_constraint():
    """Отбирает кинетику Θ требованием, что w остаётся связью потока."""
    time = sp.Symbol("t", real=True)
    radius = radius_symbol()
    a, b, d = sp.symbols("a b d", real=True, finite=True)
    u = sp.Function("u")(time, radius)
    shift = sp.Function("w")(time, radius)
    x_rate = 2*sp.diff(u, time)-shift/radius
    y_rate = (
        6*sp.diff(u, time)-shift/radius-2*sp.diff(shift, radius)
    )
    density = radius**2*(a*x_rate**2+b*x_rate*y_rate+d*y_rate**2)
    shift_equation = sp.expand(
        sp.diff(density, shift)
        -sp.diff(sp.diff(density, sp.diff(shift, radius)), radius)
    )
    forbidden = (
        shift, sp.diff(shift, radius), sp.diff(shift, radius, 2),
        sp.diff(u, time),
    )
    conditions = [sp.diff(shift_equation, item) for item in forbidden]
    solution = sp.solve(conditions, (a, d), dict=True)
    selected = sp.factor(shift_equation.subs({a: 0, d: 0}))
    return {
        "general_density": density,
        "shift_equation": shift_equation,
        "forbidden_coefficients": conditions,
        "solution": solution,
        "selected_density": sp.factor(density.subs({a: 0, d: 0})),
        "selected_shift_equation": selected,
        "symbols": {
            "a": a, "b": b, "d": d, "u": u, "w": shift,
            "time": time, "radius": radius,
        },
    }


def operational_coefficients():
    """Множители действия из физических часов и масштаба пространства."""
    f, p = sp.symbols("f p", positive=True, finite=True)
    rate = p/f
    length_scale = f**2
    volume_scale = length_scale**3
    measure = sp.factor(rate*volume_scale)
    time_coefficient = sp.factor(measure/rate**2)
    spatial_coefficient = sp.factor(measure/length_scale**2)
    return {
        "rate": rate,
        "length_scale": length_scale,
        "volume_scale": volume_scale,
        "measure": measure,
        "time_coefficient": time_coefficient,
        "spatial_coefficient": spatial_coefficient,
        "mass_coefficient": measure,
        "symbols": {"f": f, "p": p},
    }


def normalization_from_conservation():
    """Связывает нормировки Θ сохранением энергии источника Ψ."""
    c, temporal, spatial, flux = sp.symbols(
        "c C D F", positive=True, finite=True,
    )
    mixed_rate = sp.Symbol("u_tr", real=True, finite=True)
    energy_constraint_rate = sp.Eq(spatial*mixed_rate, flux)
    momentum_constraint = sp.Eq(
        4*temporal*mixed_rate, flux/c**2,
    )
    relation = sp.solve(
        (
            energy_constraint_rate,
            momentum_constraint,
        ),
        (mixed_rate, temporal), dict=True,
    )[0]
    gravitation = sp.Symbol("G", positive=True, finite=True)
    newtonian_spatial = c**4/(2*sp.pi*gravitation)
    newtonian_temporal = sp.simplify(
        relation[temporal].subs(spatial, newtonian_spatial),
    )
    background_f, background_p, multiplier = sp.symbols(
        "f0 p0 F_kin", positive=True, finite=True,
    )
    energy_rate = flux/(spatial*background_p)
    momentum_rate = (
        background_f**6*flux/(background_p**2*c**2)
        /(4*temporal*background_f**6*multiplier/background_p)
    )
    required_multiplier = sp.solve(
        sp.Eq(energy_rate, momentum_rate), multiplier,
    )[0]
    energy_weight, flux_weight = sp.symbols(
        "g_E g_J", positive=True, finite=True,
    )
    return {
        "energy_constraint_rate": energy_constraint_rate,
        "momentum_constraint": momentum_constraint,
        "relation": relation,
        "newtonian_spatial": newtonian_spatial,
        "newtonian_temporal": newtonian_temporal,
        "local_multiplier_required": required_multiplier,
        "local_multiplier_normalized": sp.simplify(
            required_multiplier.subs(spatial, 4*temporal*c**2)
        ),
        "joint_multiplier_condition": sp.simplify(
            required_multiplier*flux_weight/energy_weight
        ),
        "symbols": {
            "c": c, "C": temporal, "D": spatial,
            "F": flux, "u_tr": mixed_rate, "G": gravitation,
        },
    }


def spatial_structure_from_stellar_benchmark():
    """Устраняет слабополевую неоднозначность точным внутренним решением."""
    chi_surface = sp.Symbol("chi_surface", positive=True, finite=True)
    compactness = 1-chi_surface**2
    surface_radius = sp.Symbol("Rstar", positive=True, finite=True)
    x = sp.Symbol("x", nonnegative=True, finite=True)
    chi = sp.sqrt(1-compactness*x**2)
    isotropic_radius = (
        surface_radius*(1+chi_surface)**3/4*x/(1+chi)
    )
    spatial_response = 4*(1+chi)/(1+chi_surface)**3
    f = sp.sqrt(spatial_response)
    rate = (3*chi_surface-chi)/2
    p = sp.factor(rate*f)
    common = sp.factor(f+p)

    # Для F=F0+F2*x² и R=R1*x+O(x³) имеем
    # (F_RR+2F_R/R)|0 = 6F2/R1² = 3F_xx(0)/R_x(0)².
    center_laplacian = sp.factor(
        3*sp.diff(common, x, 2).subs(x, 0)
        /sp.diff(isotropic_radius, x).subs(x, 0)**2,
    )

    spatial_norm, ambiguity = sp.symbols(
        "D lambda", real=True, finite=True,
    )
    weak_family = sp.Symbol("f_r")*sp.Symbol("p_r")*spatial_norm + (
        ambiguity/2*(sp.Symbol("f_r")+sp.Symbol("p_r"))**2
    )
    ambiguity_residual = sp.factor(ambiguity*center_laplacian)
    return {
        "weak_family": weak_family,
        "common_profile": common,
        "center_laplacian": center_laplacian,
        "ambiguity_residual": ambiguity_residual,
        "ambiguity_solution": sp.solve(
            sp.Eq(ambiguity_residual, 0), ambiguity,
        ),
        "symbols": {
            "compactness": compactness, "chi_surface": chi_surface,
            "surface_radius": surface_radius,
            "x": x, "D": spatial_norm, "lambda": ambiguity,
        },
    }


def static_fluid_limit():
    """Выводит общую гидростатику из статических вариаций Θ–Ψ."""
    f, p, omega = sp.symbols("f p omega", positive=True, finite=True)
    h = omega*f/p
    chemical_symbol = sp.Symbol("h", positive=True, finite=True)
    pressure_function = sp.Function("P")
    pressure = pressure_function(chemical_symbol).subs(chemical_symbol, h)
    number = sp.diff(
        pressure_function(chemical_symbol), chemical_symbol,
    ).subs(chemical_symbol, h)
    energy = sp.factor(h*number-pressure)
    matter = p*f**5*pressure
    p_source = sp.simplify(sp.diff(matter, p)+f**5*energy)
    f_source = sp.simplify(
        sp.diff(matter, f)-p*f**4*(energy+6*pressure),
    )

    q, y, kappa, radius = sp.symbols(
        "q y kappa r", real=True, finite=True,
    )
    density, fluid_pressure = sp.symbols("epsilon P", finite=True)
    q_flow = -q-q**2-kappa*radius**2*density
    y_flow = (
        2*kappa*radius**2*(density+3*fluid_pressure)
        -y-y**2-2*q*y
    )
    radius_flow = radius*(1+2*q)
    pressure_flow = -(density+fluid_pressure)*y
    geometric_mass = -2*radius*q*(1+q)
    mass_flow = sp.diff(geometric_mass, q)*q_flow + (
        sp.diff(geometric_mass, radius)*radius_flow
    )
    mass_radius_derivative = sp.factor(mass_flow/radius_flow)
    first_integral = (
        (1+2*q)*y+2*q*(1+q)
        -2*kappa*radius**2*fluid_pressure
    )
    first_integral_flow = sp.factor(
        sp.diff(first_integral, q)*q_flow
        +sp.diff(first_integral, y)*y_flow
        +sp.diff(first_integral, radius)*radius_flow
        +sp.diff(first_integral, fluid_pressure)*pressure_flow
    )
    y_on_constraint = sp.solve(sp.Eq(first_integral, 0), y)[0]
    lapse_gradient = sp.factor(
        y_on_constraint/(radius*(1+2*q)),
    )
    tov_lapse_gradient = sp.factor(
        (geometric_mass+2*kappa*radius**3*fluid_pressure)
        /(radius*(radius-2*geometric_mass)),
    )
    return {
        "matter": matter,
        "chemical_potential": h,
        "number_density": number,
        "energy_density": energy,
        "p_variation_identity": p_source,
        "f_variation_identity": f_source,
        "mass_radius_derivative": mass_radius_derivative,
        "first_integral": first_integral,
        "first_integral_flow": first_integral_flow,
        "lapse_gradient_residual": sp.simplify(
            lapse_gradient-tov_lapse_gradient,
        ),
        "symbols": {
            "q": q, "y": y, "kappa": kappa, "r": radius,
            "epsilon": density, "P": fluid_pressure,
            "mass": geometric_mass,
        },
    }


def central_coordinates():
    """Положительная координата темпа и две её предельные границы."""
    chi = sp.Symbol("chi", real=True, finite=True)
    q = sp.Symbol("q", real=True, finite=True)
    f, p, mu = sp.symbols("f p mu", positive=True, finite=True)
    rate_chi = sp.exp(-chi)
    rate_q = (1-q)/(1+q)
    q_chi = sp.tanh(chi/2)
    generic = sp.Function("L")(p)
    variation_chi = sp.diff(generic.subs(p, f*rate_chi), chi)
    constraint_p = sp.diff(generic, p).subs(p, f*rate_chi)
    return {
        "chi": chi,
        "q": q,
        "f": f,
        "p": p,
        "mu": mu,
        "rate_chi": rate_chi,
        "rate_q": rate_q,
        "q_chi": q_chi,
        "phase_frequency_squared": mu**2*rate_chi**2,
        "variation_identity": sp.simplify(
            variation_chi+f*rate_chi*constraint_p,
        ),
        "reflection_identity": sp.simplify(
            q_chi.subs(chi, -chi)+q_chi,
        ),
        "inverse_rate_identity": sp.simplify(
            rate_chi.subs(chi, -chi)*rate_chi,
        ),
    }


def constraint_equations():
    """Полные энергетическая и потоковая связи и проверка их вариацией."""
    time = sp.Symbol("t", real=True)
    radius = radius_symbol()
    c, gravitation, mu = sp.symbols("c G mu", positive=True)
    f = sp.Function("f")(time, radius)
    p = sp.Function("p")(time, radius)
    w = sp.Function("w")(time, radius)
    rho = sp.Function("rho")(time, radius)
    phi = sp.Function("phi")(time, radius)
    temporal = c**2/(8*sp.pi*gravitation)
    spatial = c**4/(2*sp.pi*gravitation)

    def transported(field):
        return sp.diff(field, time)-w*sp.diff(field, radius)

    expansion = transported(f)/f
    radial_rate = 2*expansion-w/radius
    volume_rate = 6*expansion-w/radius-2*sp.diff(w, radius)
    weight = f**7/p
    theta = (
        -temporal*weight*radial_rate*volume_rate
        +spatial*sp.diff(f, radius)*sp.diff(p, radius)
    )
    matter = (
        weight*(transported(rho)**2+rho**2*transported(phi)**2)
        -p*f*c**2*(sp.diff(rho, radius)**2
                    +rho**2*sp.diff(phi, radius)**2)
        -p*f**5*mu**2*rho**2
    )
    radial_lagrangian = radius**2*(theta+matter)

    def euler(field):
        return (
            sp.diff(radial_lagrangian, field)
            -sp.diff(sp.diff(radial_lagrangian, sp.diff(field, time)), time)
            -sp.diff(sp.diff(radial_lagrangian, sp.diff(field, radius)), radius)
        )/radius**2

    energy = (
        temporal*f**7/p**2*radial_rate*volume_rate
        -spatial*(sp.diff(f, radius, 2)+2*sp.diff(f, radius)/radius)
        +sp.diff(matter, p)
    )
    momentum = (
        temporal*weight*(
            (2*sp.diff(f, radius)/f+1/radius)*volume_rate
            +(6*sp.diff(f, radius)/f+1/radius)*radial_rate
        )
        -2*temporal/radius**2*sp.diff(
            radius**2*weight*radial_rate, radius,
        )
        +sp.diff(matter, w)
    )
    return {
        "energy": energy,
        "momentum": momentum,
        "energy_variation_residual": sp.simplify(
            sp.expand(euler(p)-energy),
        ),
        "momentum_variation_residual": sp.simplify(
            sp.expand(euler(w)-momentum),
        ),
    }


def multiplicative_deformation_constraints():
    """Оставшаяся свобода двух множителей при точном внешнем эталоне."""
    radius, boundary, f, p = sp.symbols(
        "r a f p", positive=True, finite=True,
    )
    rate = p/f
    kinetic_function = sp.Function("F")(rate)
    kinetic_constraint_coefficient = sp.factor(
        -sp.diff(f**7/p*kinetic_function, p)
    )

    exterior_f = 1+boundary/radius
    exterior_p = 1-boundary/radius
    exterior_rate = exterior_p/exterior_f
    spatial_derivative = sp.Symbol("J_prime", real=True, finite=True)
    static_energy_residual = sp.factor(spatial_derivative*radius**2*(
        sp.diff(exterior_f, radius)*sp.diff(exterior_p, radius)/exterior_f
        -sp.diff(exterior_rate, radius)*sp.diff(exterior_f, radius)
    ))
    return {
        "kinetic_constraint_coefficient": kinetic_constraint_coefficient,
        "static_energy_residual": static_energy_residual,
        "symbols": {"r": radius, "a": boundary, "s": rate},
    }


if __name__ == "__main__":
    result = derive()
    print("Ранг матрицы скоростей Θ:", result["theta_hessian_rank"])
    print("Первичные импульсы:", result["momenta"])
    print("Источники связей от Ψ:", result["matter_sources"])
    print("Линейные вакуумные уравнения:", linear_vacuum_equations())
    print(
        "Отбор кинетики связью переноса:",
        kinetic_structure_from_transfer_constraint(),
    )
    print("Операционные множители:", operational_coefficients())
    print("Нормировка из сохранения:", normalization_from_conservation())
    print(
        "Пространственный член из внутреннего эталона:",
        spatial_structure_from_stellar_benchmark(),
    )
    print("Общий гидростатический предел:", static_fluid_limit())
    print("Предельные координаты:", central_coordinates())
    print("Невязки полных связей:", {
        name: value for name, value in constraint_equations().items()
        if name.endswith("residual")
    })
