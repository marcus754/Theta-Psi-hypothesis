"""Символьная проверка фазовой связи Θ–Ψ.

Модуль не задаёт неизвестную кинетику Θ. Он проверяет ту часть совместного
действия, которая уже ограничена ходом часов и радиальным распространением.
"""

import sympy as sp


def symbols():
    positive = dict(positive=True, finite=True)
    f, p, rho, c, mu = sp.symbols("f p rho c mu", **positive)
    w, rho_t, rho_r, phi_t, phi_r = sp.symbols(
        "w rho_t rho_r phi_t phi_r", real=True, finite=True,
    )
    return f, p, w, rho, rho_t, rho_r, phi_t, phi_r, c, mu


def derive():
    f, p, w, rho, rho_t, rho_r, phi_t, phi_r, c, mu = symbols()
    amplitude_time = rho_t-w*rho_r
    phase_time = phi_t-w*phi_r
    time_weight = f**7/p
    space_weight = p*f*c**2
    mass_weight = p*f**5

    phase_lagrangian = (
        time_weight*rho**2*phase_time**2
        -space_weight*rho**2*phi_r**2
    )
    lagrangian = (
        time_weight*(amplitude_time**2+rho**2*phase_time**2)
        -space_weight*(rho_r**2+rho**2*phi_r**2)
        -mass_weight*mu**2*rho**2
    )

    phase_momentum = sp.diff(lagrangian, phi_t)
    phase_current = sp.diff(lagrangian, phi_r)
    sources = {
        "f": sp.diff(phase_lagrangian, f),
        "p": sp.diff(phase_lagrangian, p),
        "w": sp.diff(phase_lagrangian, w),
    }
    conjugation = {phi_t: -phi_t, phi_r: -phi_r}
    source_conjugation_residuals = {
        name: sp.simplify(source.subs(conjugation)-source)
        for name, source in sources.items()
    }
    frequency_squared = sp.simplify(mass_weight*mu**2/time_weight)
    radial_speed_squared = sp.simplify(space_weight/time_weight)

    variables = {"f": f, "p": p, "w": w}
    reciprocity = {
        name: sp.simplify(
            sp.diff(phase_momentum, variable)
            -sp.diff(source, phi_t)
        )
        for (name, source), variable in zip(sources.items(), variables.values())
    }
    return {
        "lagrangian": lagrangian,
        "phase_lagrangian": phase_lagrangian,
        "phase_momentum": phase_momentum,
        "phase_current": phase_current,
        "sources": sources,
        "source_conjugation_residuals": source_conjugation_residuals,
        "phase_transfer_source_residual": sp.simplify(
            sources["w"]+phase_momentum*phi_r
        ),
        "current_conjugation_residual": sp.simplify(
            phase_momentum.subs(conjugation)+phase_momentum
        ),
        "frequency_squared": frequency_squared,
        "radial_speed_squared": radial_speed_squared,
        "reciprocity": reciprocity,
        "symbols": {
            "f": f, "p": p, "w": w, "rho": rho,
            "rho_t": rho_t, "rho_r": rho_r,
            "phi_t": phi_t, "phi_r": phi_r, "c": c, "mu": mu,
        },
    }


def scalar_rate_phase_sector():
    """Сравнить выражения единого хода Θ в двух координатных режимах.

    B=C_x/C_t является отношением коэффициентов, не новым физическим полем.
    Его вывод требует правила измерения расстояния из Θ–Ψ.
    """
    s, mu, c, k = sp.symbols(
        "s mu c k", positive=True, finite=True,
    )
    z = sp.Function("Z")(s)
    b = sp.Function("B")(s)
    c_t = z
    c_x = b*z
    c_m = s**2*z
    omega = sp.sqrt(s**2*mu**2+c**2*b*k**2)
    dispersion_residual = sp.simplify(
        c_t*omega**2-c**2*c_x*k**2-c_m*mu**2,
    )
    group_speed = sp.simplify(sp.diff(omega, k))
    uniform_frequency_residual = sp.factor(
        omega**2-s**2*(mu**2+c**2*k**2)
    )
    external_b = s**2*(1+s)**4/16
    candidate_b = s**4
    light_speed_difference = sp.factor(
        sp.sqrt(candidate_b)-s*(1+s)**2/4
    )
    external_uniform_residual = sp.factor(
        uniform_frequency_residual.subs(b, external_b)
    )
    escape_k_squared = mu**2*(1-s**2)/(c**2*b)
    escape_local_speed_squared = sp.factor(
        c**4*b*escape_k_squared/mu**2
    )
    time_norm, space_norm, amplitude_norm = sp.symbols(
        "time_norm space_norm amplitude_norm", real=True,
    )
    theta_source = sp.diff(
        z*(time_norm-c**2*b*space_norm-s**2*mu**2*amplitude_norm),
        s,
    )
    resting_source = sp.simplify(theta_source.subs({
        time_norm: s**2*mu**2*amplitude_norm,
        space_norm: 0,
    }))
    charge, amplitude_sq = sp.symbols(
        "Q amplitude_sq", positive=True, finite=True,
    )
    fixed_charge_energy = (
        charge**2/(4*z*amplitude_sq)
        +z*s**2*mu**2*amplitude_sq
    )
    minimizing_amplitude_sq = charge/(2*z*s*mu)
    minimum_charge_energy = sp.simplify(
        fixed_charge_energy.subs(amplitude_sq, minimizing_amplitude_sq)
    )
    return {
        "coefficient_ratios": (c_t, c_x, c_m),
        "dispersion_residual": dispersion_residual,
        "rest_frequency": sp.simplify(omega.subs(k, 0)),
        "group_speed": group_speed,
        "theta_source": theta_source,
        "uniform_frequency_residual": uniform_frequency_residual,
        "external_b": external_b,
        "candidate_b": candidate_b,
        "light_speed_difference": light_speed_difference,
        "resting_source": resting_source,
        "fixed_charge_energy": fixed_charge_energy,
        "minimizing_amplitude_sq": minimizing_amplitude_sq,
        "minimum_charge_energy": minimum_charge_energy,
        "external_uniform_residual": external_uniform_residual,
        "escape_k_squared": escape_k_squared,
        "escape_local_speed_squared": escape_local_speed_squared,
        "symbols": {
            "s": s, "mu": mu, "c": c, "k": k, "B": b, "Z": z,
            "Q": charge, "amplitude_sq": amplitude_sq,
        },
    }


def common_matter_weight_for_null_packet():
    """Общий множитель Ψ не меняет отношение источников светового пакета."""
    f, p, light, phase_radius = sp.symbols(
        "f p c phi_r", positive=True, finite=True,
    )
    phase_time, transfer = sp.symbols("phi_t w", real=True, finite=True)
    rate = p/f
    weight = sp.Function("Z")(rate)
    transported_phase = phase_time-transfer*phase_radius
    unweighted = (
        f**7/p*transported_phase**2
        -p*f*light**2*phase_radius**2
    )
    weighted = weight*unweighted
    outward_null_phase = {
        phase_time: transfer*phase_radius
        +light*p*phase_radius/f**3
    }
    energy = phase_time*sp.diff(weighted, phase_time)-weighted
    unweighted_energy = phase_time*sp.diff(unweighted, phase_time)-unweighted
    flux = -phase_time*sp.diff(weighted, phase_radius)
    unweighted_flux = -phase_time*sp.diff(unweighted, phase_radius)
    return {
        "null_lagrangian": sp.simplify(unweighted.subs(outward_null_phase)),
        "extra_clock_source_on_null_packet": sp.simplify(
            (sp.diff(weighted, p)-weight*sp.diff(unweighted, p))
            .subs(outward_null_phase)
        ),
        "extra_transfer_source": sp.simplify(
            sp.diff(weighted, transfer)-weight*sp.diff(unweighted, transfer)
        ),
        "energy_weight_residual": sp.simplify(energy-weight*unweighted_energy),
        "flux_weight_residual": sp.simplify(flux-weight*unweighted_flux),
    }


def theta_vacuum_mode():
    """Проверить моду Θ для простого квадратичного вакуумного члена."""
    a, kappa, mass_sq, wave_number = sp.symbols(
        "A_0 K_0 m_0_sq k", positive=True, finite=True,
    )
    frequency = sp.symbols("omega", real=True, finite=True)
    dispersion = sp.factor(
        (-a*frequency**2+kappa*wave_number**2+mass_sq)/a,
    )
    constraint_at_zero_kinetic = kappa*wave_number**2+mass_sq
    return {
        "dispersion_residual": sp.simplify(
            dispersion + frequency**2
            - (kappa*wave_number**2+mass_sq)/a
        ),
        "frequency_squared": sp.factor(
            (kappa*wave_number**2+mass_sq)/a,
        ),
        "zero_kinetic_spatial_constraint": constraint_at_zero_kinetic,
    }


def vacuum_kinetic_mixing():
    """Проверить отсутствие квадратичного смешения при Ψ=0 и симметрии фазы."""
    real_part, imag_part = sp.symbols("psi_re psi_im", real=True)
    s_t, real_t, imag_t = sp.symbols("s_t psi_re_t psi_im_t", real=True)
    a, b, theta_weight, phase_weight = sp.symbols(
        "a b A Z", real=True,
    )
    mixed = s_t*(
        a*(real_part*real_t+imag_part*imag_t)
        +b*(real_part*imag_t-imag_part*real_t)
    )
    quadratic = theta_weight*s_t**2/2+phase_weight*(real_t**2+imag_t**2)
    velocities = (s_t, real_t, imag_t)
    vacuum = {real_part: 0, imag_part: 0}
    return {
        "mixed_hessian_at_vacuum": sp.hessian(mixed, velocities).subs(vacuum),
        "kinetic_hessian_at_vacuum": sp.hessian(quadratic+mixed, velocities).subs(vacuum),
        "symbols": {"A": theta_weight, "Z": phase_weight},
    }


def condensate_kinetic_degeneracy():
    """Найти условие связи скоростей Θ и амплитуды при ненулевом фоне Ψ."""
    a, b, d, phase_weight, amplitude = sp.symbols(
        "A B D Z rho_0", positive=True, finite=True,
    )
    rate, mass = sp.symbols("s mu", positive=True, finite=True)
    s_t, rho_t, phi_t = sp.symbols("s_t rho_t phi_t", real=True)
    kinetic = (
        a*s_t**2/2+b*s_t*rho_t+d*rho_t**2/2
        +phase_weight*amplitude**2*phi_t**2/2
    )
    hessian = sp.hessian(kinetic, (s_t, rho_t, phi_t))
    scalar_determinant = sp.factor(hessian[:2, :2].det())
    free_phase_density = phase_weight*amplitude**2*(phi_t**2-rate**2*mass**2)
    free_phase_energy = sp.factor(
        phi_t*sp.diff(free_phase_density, phi_t)-free_phase_density
    )
    return {
        "hessian": hessian,
        "scalar_determinant": scalar_determinant,
        "degenerate_theta_coefficient": sp.solve(scalar_determinant, a)[0],
        "rotating_background_energy": free_phase_energy.subs(phi_t, rate*mass),
        "symbols": {
            "A": a, "B": b, "D": d, "Z": phase_weight,
            "rho_0": amplitude, "s": rate, "mu": mass,
        },
    }


def radial_transfer_curl():
    """Радиальный перенос не определяет вихревой член полного действия."""
    x, y, z = sp.symbols("x y z", real=True)
    radius = sp.sqrt(x**2+y**2+z**2)
    amplitude = sp.Function("b")(radius)
    components = [amplitude*axis/radius for axis in (x, y, z)]
    curl = (
        sp.diff(components[2], y)-sp.diff(components[1], z),
        sp.diff(components[0], z)-sp.diff(components[2], x),
        sp.diff(components[1], x)-sp.diff(components[0], y),
    )
    return tuple(sp.simplify(component) for component in curl)


def phase_gradient_redefinition():
    """Градиент одного хода в фазе устраняется заменой фазовой переменной."""
    rate = sp.Symbol("s", positive=True, finite=True)
    phase_time, phase_radius, rate_time, rate_radius = sp.symbols(
        "phi_t phi_r s_t s_r", real=True, finite=True,
    )
    transfer = sp.Symbol("w", real=True, finite=True)
    connection = sp.Function("A")(rate)
    primitive = sp.Integral(connection, rate)
    shifted_time = (
        phase_time-transfer*phase_radius
        +connection*(rate_time-transfer*rate_radius)
    )
    redefined_time = (
        phase_time+sp.diff(primitive, rate)*rate_time
        -transfer*(phase_radius+sp.diff(primitive, rate)*rate_radius)
    )
    shifted_radius = phase_radius+connection*rate_radius
    redefined_radius = phase_radius+sp.diff(primitive, rate)*rate_radius

    first, second = sp.symbols("q1 q2", real=True, finite=True)
    first_component = sp.Function("A1")(first, second)
    second_component = sp.Function("A2")(first, second)
    curvature = sp.diff(second_component, first)-sp.diff(first_component, second)
    nonexact_example = (
        sp.diff(first/2, first)-sp.diff(-second/2, second)
    )
    return {
        "transported_phase_residual": sp.simplify(
            shifted_time-redefined_time
        ),
        "radial_phase_residual": sp.simplify(
            shifted_radius-redefined_radius
        ),
        "two_component_curvature": curvature,
        "nonexact_example_curvature": sp.simplify(nonexact_example),
    }


def transverse_phase_connection_source():
    """Поперечная вариация неточной связи остаётся на центральной ветви."""
    rate = sp.Symbol("s", positive=True, finite=True)
    rate_time, transverse_time = sp.symbols("s_t y_t", real=True)
    phase_time, phase_acceleration, transverse_acceleration = sp.symbols(
        "phi_t phi_tt y_tt", real=True,
    )
    connection = sp.Function("B")(rate)
    connection_slope = sp.diff(connection, rate)
    current = phase_time+connection*transverse_time
    current_time = (
        phase_acceleration
        +connection*transverse_acceleration
        +connection_slope*rate_time*transverse_time
    )
    phase_equation = -current_time
    transverse_equation = -connection*current_time-connection_slope*rate_time*current
    temporal_current, radial_current, radial_rate = sp.symbols(
        "j_t j_r s_r", real=True, finite=True,
    )
    matter_velocity = radial_current/temporal_current
    kinetic_weight = sp.Symbol("Z", positive=True, finite=True)
    phase_kinetic = kinetic_weight*current**2/2
    velocity_hessian = sp.hessian(
        phase_kinetic, (phase_time, transverse_time)
    )
    central_source = -connection_slope*rate_time*phase_time
    return {
        "variation_identity_residual": sp.simplify(
            transverse_equation-connection*phase_equation
            +connection_slope*rate_time*current
        ),
        "transverse_source_on_phase_equation_and_central_branch":
            central_source,
        "conjugate_source_sum": sp.simplify(
            central_source+central_source.subs(phase_time, -phase_time)
        ),
        "material_rate_projection_residual": sp.simplify(
            temporal_current*rate_time+radial_current*radial_rate
            -temporal_current*(rate_time+matter_velocity*radial_rate)
        ),
        "phase_velocity_hessian": velocity_hessian,
        "phase_velocity_hessian_determinant": sp.factor(
            velocity_hessian.det()
        ),
    }


def orientation_rapidity_branch():
    """Связать ход, пространственный отклик и поворот исходящего луча."""
    rate, length, rapidity = sp.symbols(
        "s L chi", positive=True, finite=True,
    )
    angle = sp.Symbol("alpha", real=True)
    beta = sp.tanh(rapidity)
    cone_cosine = (1-beta**2)/(1+beta**2)
    cone_sine = -2*beta/(1+beta**2)
    g_time = -rate**2*cone_cosine
    g_cross = -rate*length*cone_sine
    g_radius = length**2*cone_cosine
    outward_slope = rate*(1-beta)/(length*(1+beta))
    angle_rapidity = sp.atanh(-sp.tan(angle))
    return {
        "null_residual": sp.factor(
            g_time+2*g_cross*outward_slope
            +g_radius*outward_slope**2
        ),
        "exponential_slope_residual": sp.simplify(
            outward_slope-rate*sp.exp(-2*rapidity)/length
        ),
        "angle_distance_residual": sp.trigsimp(
            sp.diff(angle_rapidity, angle)+1/sp.cos(2*angle)
        ),
        "orientation_kinetic_weight": sp.trigsimp(
            sp.diff(angle_rapidity, angle)**2
        ),
    }


def reduced_oriented_action():
    """Алгебра сокращённого совместного действия Θ и фазового Ψ."""
    rate, length, beta, mu = sp.symbols(
        "s L beta mu", positive=True, finite=True,
    )
    phase_time, phase_radius = sp.symbols("phi_t phi_r", real=True)
    amplitude, frequency = sp.symbols("A omega", positive=True)
    cone_cosine = (1-beta**2)/(1+beta**2)
    cone_sine = -2*beta/(1+beta**2)
    radial_phase = rate*length**3*(
        cone_cosine*phase_time**2/rate**2
        +2*cone_sine*phase_time*phase_radius/(rate*length)
        -cone_cosine*phase_radius**2/length**2
        -mu**2*amplitude**2
    )
    phase_energy = sp.factor(
        phase_time*sp.diff(radial_phase, phase_time)-radial_phase
    )
    rest_lagrangian = radial_phase.subs({
        beta: 0, phase_time: amplitude*frequency, phase_radius: 0,
    })
    charge = sp.diff(rest_lagrangian, frequency)
    rest_energy = sp.factor(frequency*charge-rest_lagrangian)
    clock, charge_fixed, radius, source_mass, gravity, c, scale = sp.symbols(
        "u Q r M G c ell", positive=True, finite=True,
    )
    clock_rate = sp.exp(-clock)
    point_profile = gravity*source_mass*(1-sp.exp(-radius/scale))/(
        c**2*radius
    )
    point_laplacian = (
        sp.diff(point_profile, radius, 2)
        +2*sp.diff(point_profile, radius)/radius
    )
    point_bilaplacian = (
        sp.diff(point_laplacian, radius, 2)
        +2*sp.diff(point_laplacian, radius)/radius
    )
    return {
        "phase_energy": phase_energy,
        "phase_energy_cross_residual": sp.simplify(
            sp.diff(phase_energy, phase_time, phase_radius)
        ),
        "rest_charge": charge,
        "orientation_source_at_vacuum": sp.simplify(
            sp.diff(radial_phase, beta).subs(beta, 0)
        ),
        "orientation_source_conjugation_residual": sp.simplify(
            sp.diff(radial_phase, beta).subs({
                beta: 0,
                phase_time: -phase_time,
                phase_radius: -phase_radius,
            })-sp.diff(radial_phase, beta).subs(beta, 0)
        ),
        "rest_energy_identity": sp.simplify(
            (rest_energy-rate*mu*charge).subs(frequency, rate*mu)
        ),
        "fixed_charge_source": sp.diff(
            clock_rate*mu*charge_fixed, clock
        ),
        "newton_coefficient": c**4/(4*sp.pi*gravity),
        "point_profile": point_profile,
        "point_center": sp.limit(point_profile, radius, 0, dir="+"),
        "point_exterior_residual": sp.simplify(
            -point_laplacian+scale**2*point_bilaplacian
        ),
    }


if __name__ == "__main__":
    result = derive()
    for name in (
        "phase_momentum", "phase_current",
        "frequency_squared", "radial_speed_squared", "reciprocity",
    ):
        print(f"{name}: {result[name]}")
    print("Скалярный фазовый член:", scalar_rate_phase_sector())
    print("Вакуумная мода Θ:", theta_vacuum_mode())
