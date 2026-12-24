"""Проверка сферического кандидата действия с двумя откликами.

Поля s, L и rho обозначают ход и два радиальных коэффициента.
Их действие алгебраически совпадает со сферическим действием ОТО
с точностью до граничной производной. Это проверка соответствия,
а не самостоятельный вывод действия Θ–Ψ в прямом пространстве.
"""

import sympy as sp

from фазовая_жидкость_из_уравнения_состояния import causal_quadratic_polytrope


def coefficient_selection():
    """Найти коэффициенты в выбранном классе первых производных."""
    radius, f, p, f_r, p_r = sp.symbols(
        "R f p f_r p_r", positive=True, finite=True,
    )
    radial_scale = f**2
    sphere_radius = radius*f**2
    clock = p/f
    sphere_radius_r = f**2+2*radius*f*f_r
    clock_r = p_r/f-p*f_r/f**2
    first, second, third, boundary = sp.symbols(
        "A B C H", real=True, finite=True,
    )
    density = (
        first*clock*radial_scale
        +second*clock*sphere_radius_r**2/radial_scale
        +third*clock_r*sphere_radius*sphere_radius_r/radial_scale
    )
    target = (
        8*radius**2*f_r*p_r
        +boundary*(f*p+radius*f_r*p+radius*f*p_r)
    )
    difference = sp.Poly(
        sp.expand(density-target), f_r, p_r,
    )
    solution = sp.solve(
        difference.coeffs(),
        (first, second, third, boundary),
        dict=True,
    )
    return {
        "coefficient_solution": solution,
        "isotropic_identity": sp.factor(
            difference.as_expr().subs(solution[0]),
        ),
    }


def directional_equation():
    """Варьировать радиальный масштаб до наложения изотропии."""
    radius = sp.Symbol("R", positive=True, finite=True)
    f = sp.Function("f")(radius)
    p = sp.Function("p")(radius)
    anisotropy = sp.Function("eta")(radius)
    clock = p/f
    radial_scale = f**2*sp.exp(anisotropy)
    sphere_radius = radius*f**2
    sphere_radius_r = sp.diff(sphere_radius, radius)
    density = (
        2*clock*radial_scale
        +2*clock*sphere_radius_r**2/radial_scale
        +4*sp.diff(clock, radius)
        *sphere_radius*sphere_radius_r/radial_scale
    )
    anisotropy_equation = sp.factor(
        sp.diff(density, anisotropy),
    )
    isotropic_equation = sp.factor(
        anisotropy_equation.subs(anisotropy, 0),
    )
    isotropic_density = sp.factor(density.subs(anisotropy, 0))
    isotropic_identity = sp.factor(
        isotropic_density
        -8*radius**2*sp.diff(f, radius)*sp.diff(p, radius)
        -4*sp.diff(radius*f*p, radius)
    )

    mass_charge, clock_charge = sp.symbols(
        "a b", real=True, finite=True,
    )
    exterior = {
        f: 1+mass_charge/radius,
        p: 1+clock_charge/radius,
    }
    exterior_equation = sp.factor(
        isotropic_equation.subs(exterior).doit(),
    )
    return {
        "density": density,
        "isotropic_identity": isotropic_identity,
        "isotropic_directional_equation": isotropic_equation,
        "exterior_directional_equation": exterior_equation,
        "physical_branch": sp.factor(
            exterior_equation.subs(clock_charge, -mass_charge),
        ),
        "symbols": {
            "R": radius, "f": f, "p": p,
            "a": mass_charge, "b": clock_charge,
        },
    }


def fluid_directional_identity():
    """Сопоставить вариацию Θ и давление фазовой жидкости."""
    result = directional_equation()
    symbols = result["symbols"]
    radius, f, p = symbols["R"], symbols["f"], symbols["p"]
    gravitation, light, pressure = sp.symbols(
        "G c P", positive=True, finite=True,
    )
    rate = p/f
    area_radius = radius*f**2
    q = radius*sp.diff(f, radius)/f
    y = radius*sp.diff(rate, radius)/rate
    kappa = 2*sp.pi*gravitation/light**4
    first_integral = (
        (1+2*q)*y+2*q*(1+q)
        -2*kappa*area_radius**2*pressure
    )
    # Материя: 4π s L rho² P(omega/s), где omega/s
    # не зависит от радиальной анизотропии при фиксированном s.
    total_anisotropy_equation = (
        light**4/(4*gravitation)
        *result["isotropic_directional_equation"]
        +4*sp.pi*radius**2*p*f**5*pressure
    )
    return {
        "first_integral": sp.factor(first_integral),
        "directional_equation": sp.factor(total_anisotropy_equation),
        "identity_residual": sp.simplify(
            total_anisotropy_equation
            +light**4*f*p/gravitation*first_integral
        ),
        "symbols": {
            "R": radius, "G": gravitation,
            "c": light, "P": pressure,
        },
    }


def dynamic_completion_checks():
    """Проверить нестационарное направленное действие в сферической ветви."""
    time, radius = sp.symbols("t R", positive=True, finite=True)
    f = sp.Function("f")(time, radius)
    p = sp.Function("p")(time, radius)
    anisotropy = sp.Function("eta")(time, radius)
    transfer = sp.Function("w")(time, radius)
    clock = p/f
    radial_scale = f**2*sp.exp(anisotropy)
    sphere_radius = radius*f**2

    def transported(value):
        return sp.diff(value, time)-transfer*sp.diff(value, radius)

    radial_rate = (
        transported(radial_scale)/radial_scale
        -sp.diff(transfer, radius)
    )
    tangential_rate = transported(sphere_radius)/sphere_radius
    spatial = (
        2*clock*radial_scale
        +2*clock*sp.diff(sphere_radius, radius)**2/radial_scale
        +4*sp.diff(clock, radius)
        *sphere_radius*sp.diff(sphere_radius, radius)/radial_scale
    )
    kinetic = (
        -radial_scale*sphere_radius**2/clock
        *(4*radial_rate*tangential_rate+2*tangential_rate**2)
    )
    isotropic = {anisotropy: 0}
    local_f_rate = transported(f)/f
    x_rate = 2*local_f_rate-transfer/radius
    y_rate = (
        6*local_f_rate-transfer/radius
        -2*sp.diff(transfer, radius)
    )
    expected_kinetic = (
        -2*radius**2*f**7/p*x_rate*y_rate
    )
    matter_time = radial_scale*sphere_radius**2/clock
    matter_space = clock*sphere_radius**2/radial_scale
    matter_mass = clock*radial_scale*sphere_radius**2

    mass_charge = sp.Symbol("a", positive=True, finite=True)
    clock_charge = sp.Function("b")(time)
    exterior = {
        f: 1+mass_charge/radius,
        p: 1+clock_charge/radius,
        transfer: 0,
    }
    exterior_kinetic = sp.simplify(
        kinetic.subs(exterior).doit(),
    )
    exterior_spatial = sp.simplify(
        spatial.subs(exterior).doit(),
    )
    exterior_directional_equation = sp.factor(
        sp.diff(exterior_spatial, anisotropy).subs(isotropic),
    )

    return {
        "spatial": spatial,
        "kinetic": kinetic,
        "isotropic_kinetic_residual": sp.simplify(
            kinetic.subs(isotropic).doit()-expected_kinetic,
        ),
        "isotropic_matter_time_residual": sp.simplify(
            matter_time.subs(isotropic)-radius**2*f**7/p,
        ),
        "isotropic_matter_space_residual": sp.simplify(
            matter_space.subs(isotropic)-radius**2*p*f,
        ),
        "isotropic_matter_mass_residual": sp.simplify(
            matter_mass.subs(isotropic)-radius**2*p*f**5,
        ),
        "exterior_kinetic": exterior_kinetic,
        "exterior_directional_equation": exterior_directional_equation,
        "symbols": {"t": time, "R": radius, "a": mass_charge},
    }


def vacuum_mass_identities():
    """Две точные связи операционной массы с вакуумными вариациями."""
    time, radius = sp.symbols("t R", positive=True, finite=True)
    clock = sp.Function("s")(time, radius)
    radial_scale = sp.Function("L")(time, radius)
    sphere_radius = sp.Function("rho")(time, radius)
    transfer = sp.Function("w")(time, radius)

    def transported(value):
        return sp.diff(value, time)-transfer*sp.diff(value, radius)

    radial_rate = (
        transported(radial_scale)/radial_scale
        -sp.diff(transfer, radius)
    )
    tangential_rate = transported(sphere_radius)/sphere_radius
    density = (
        2*clock*radial_scale
        +2*clock*sp.diff(sphere_radius, radius)**2/radial_scale
        +4*sp.diff(clock, radius)*sphere_radius
        *sp.diff(sphere_radius, radius)/radial_scale
        -radial_scale*sphere_radius**2/clock
        *(4*radial_rate*tangential_rate+2*tangential_rate**2)
    )

    def equation(field):
        return (
            sp.diff(density, field)
            -sp.diff(
                sp.diff(density, sp.diff(field, time)), time,
            )
            -sp.diff(
                sp.diff(density, sp.diff(field, radius)), radius,
            )
        )

    clock_equation = equation(clock)
    transfer_equation = equation(transfer)
    radial_equation = equation(radial_scale)
    sphere_equation = equation(sphere_radius)
    mass_length = sphere_radius/2*(
        1+transported(sphere_radius)**2/clock**2
        -sp.diff(sphere_radius, radius)**2/radial_scale**2
    )
    radial_mass_identity = (
        sp.diff(mass_length, radius)
        -sp.diff(sphere_radius, radius)/(4*radial_scale)
        *clock_equation
        +transported(sphere_radius)/(4*radial_scale*clock)
        *transfer_equation
    )
    time_mass_identity = (
        transported(mass_length)
        -transported(sphere_radius)/(4*clock)
        *radial_equation
        -clock*sp.diff(sphere_radius, radius)/(4*radial_scale**3)
        *transfer_equation
    )
    return {
        "radial_identity_residual": sp.factor(radial_mass_identity),
        "time_identity_residual": sp.factor(time_mass_identity),
        "mass_length": mass_length,
        "field_equations": (
            clock_equation, radial_equation,
            sphere_equation, transfer_equation,
        ),
        "symbols": {
            "t": time, "R": radius, "s": clock,
            "L": radial_scale, "rho": sphere_radius,
            "w": transfer,
        },
    }


def radial_relabeling_identity():
    """Показать ненулевой перенос как смену радиальных меток."""
    time, radius, old_radius = sp.symbols(
        "t x R", positive=True, finite=True,
    )
    mapping = sp.Function("F")(time, radius)
    old_clock = sp.Function("s0")(old_radius)
    old_scale = sp.Function("L0")(old_radius)
    old_sphere = sp.Function("rho0")(old_radius)
    pullback = lambda value: value.subs(old_radius, mapping)
    clock = pullback(old_clock)
    radial_scale = pullback(old_scale)*sp.diff(mapping, radius)
    sphere_radius = pullback(old_sphere)
    transfer = sp.diff(mapping, time)/sp.diff(mapping, radius)

    def transported(value):
        return sp.diff(value, time)-transfer*sp.diff(value, radius)

    radial_rate = (
        transported(radial_scale)/radial_scale
        -sp.diff(transfer, radius)
    )
    tangential_rate = transported(sphere_radius)/sphere_radius
    spatial = (
        2*clock*radial_scale
        +2*clock*sp.diff(sphere_radius, radius)**2/radial_scale
        +4*sp.diff(clock, radius)*sphere_radius
        *sp.diff(sphere_radius, radius)/radial_scale
    )
    old_spatial = (
        2*old_clock*old_scale
        +2*old_clock*sp.diff(old_sphere, old_radius)**2/old_scale
        +4*sp.diff(old_clock, old_radius)*old_sphere
        *sp.diff(old_sphere, old_radius)/old_scale
    )
    mass_charge = sp.Symbol("a", positive=True, finite=True)
    exterior_clock = (mapping-mass_charge)/(mapping+mass_charge)
    exterior_scale = (
        (1+mass_charge/mapping)**2*sp.diff(mapping, radius)
    )
    exterior_sphere = mapping*(1+mass_charge/mapping)**2
    exterior_mass = sp.factor(
        exterior_sphere/2*(
            1+transported(exterior_sphere)**2/exterior_clock**2
            -sp.diff(exterior_sphere, radius)**2/exterior_scale**2
        )
    )
    return {
        "radial_rate_residual": sp.simplify(radial_rate),
        "tangential_rate_residual": sp.simplify(tangential_rate),
        "spatial_density_residual": sp.simplify(
            spatial-pullback(old_spatial)*sp.diff(mapping, radius),
        ),
        "exterior_mass_residual": sp.simplify(
            exterior_mass-2*mass_charge,
        ),
    }


def moving_surface_conditions():
    """Проверить отсутствие поверхностного источника фазовой жидкости."""
    clock, radial_scale, sphere_radius = sp.symbols(
        "s L rho", positive=True, finite=True,
    )
    transfer, phase_time, phase_radius = sp.symbols(
        "w phi_t phi_r", real=True, finite=True,
    )
    light = sp.Symbol("c", positive=True, finite=True)
    equation_of_state = causal_quadratic_polytrope()
    rest_mass = equation_of_state["mass"]
    chemical_symbol = equation_of_state["h"]
    transported_phase = phase_time-transfer*phase_radius
    chemical = sp.sqrt(
        transported_phase**2/clock**2
        -light**2*phase_radius**2/radial_scale**2
    )
    pressure = equation_of_state["pressure"].subs(
        chemical_symbol, chemical,
    )
    density = equation_of_state["density"].subs(
        chemical_symbol, chemical,
    )
    energy = equation_of_state["energy"].subs(
        chemical_symbol, chemical,
    )
    matter = clock*radial_scale*sphere_radius**2*pressure
    phase_time_flux = sp.diff(matter, phase_time)
    phase_radius_flux = sp.diff(matter, phase_radius)
    phase_velocity = sp.factor(
        -transfer
        -light**2*clock**2*phase_radius
        /(radial_scale**2*transported_phase)
    )
    current_identity = sp.simplify(
        phase_radius_flux-phase_time_flux*phase_velocity,
    )

    sphere_radius_r, clock_r = sp.symbols(
        "rho_r s_r", real=True, finite=True,
    )
    spatial_density = (
        2*clock*radial_scale
        +2*clock*sphere_radius_r**2/radial_scale
        +4*clock_r*sphere_radius*sphere_radius_r/radial_scale
    )
    clock_boundary_flux = sp.diff(spatial_density, clock_r)

    time, radius = sp.symbols("t R", real=True)
    cell_density = sp.Function("n")(time, radius)
    volume = sp.Function("A")(time, radius)
    velocity = sp.Function("v")(time, radius)
    conservation = (
        sp.diff(volume*cell_density, time)
        +sp.diff(volume*cell_density*velocity, radius)
    )
    density_time, density_radius = sp.symbols(
        "n_t n_r", real=True, finite=True,
    )
    surface_conservation = sp.factor(
        conservation.expand().subs({
            sp.diff(cell_density, time): density_time,
            sp.diff(cell_density, radius): density_radius,
        }).subs(cell_density, 0),
    )
    return {
        "surface_pressure": sp.simplify(
            pressure.subs(chemical, rest_mass),
        ),
        "surface_density": sp.simplify(
            density.subs(chemical, rest_mass),
        ),
        "surface_energy": sp.simplify(
            energy.subs(chemical, rest_mass),
        ),
        "current_identity": current_identity,
        "surface_velocity": phase_velocity,
        "clock_boundary_flux": clock_boundary_flux,
        "surface_conservation": surface_conservation,
        "symbols": {
            "A": volume, "n": cell_density,
            "v": velocity, "R": radius, "t": time,
            "n_t": density_time, "n_r": density_radius,
            "rho": sphere_radius, "rho_r": sphere_radius_r,
            "L": radial_scale,
        },
    }


if __name__ == "__main__":
    print("Коэффициенты:", coefficient_selection())
    print("Направленная связь:", directional_equation())
    print("Жидкость:", fluid_directional_identity())
    print("Динамика:", dynamic_completion_checks())
    result = vacuum_mass_identities()
    print("Тождества массы:", result["radial_identity_residual"],
          result["time_identity_residual"])
    print("Смена радиальных меток:", radial_relabeling_identity())
    result = moving_surface_conditions()
    print("Граница:", result["surface_pressure"],
          result["surface_density"], result["surface_energy"],
          result["current_identity"])
