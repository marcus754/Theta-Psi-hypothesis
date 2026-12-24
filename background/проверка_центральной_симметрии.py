"""Центральная симметрия двух способов остановки наблюдаемой фазы."""

import sympy as sp


def phase_rate_factorization():
    """Вывести полевой и кинематический множители из фазового блока."""
    f, p, mu, c, wave_number, local_wave_number = sp.symbols(
        "f p mu c k k_local", positive=True, finite=True,
    )
    time_coefficient = f**7/p
    space_coefficient = p*f
    mass_coefficient = p*f**5
    field_rate = p/f
    physical_wave_number = wave_number/f**2

    coordinate_frequency_squared = sp.factor(
        (
            space_coefficient*c**2*wave_number**2
            + mass_coefficient*mu**2
        )/time_coefficient,
    )
    local_frequency_squared = sp.factor(
        coordinate_frequency_squared/field_rate**2,
    )
    local_dispersion = mu**2+c**2*local_wave_number**2
    local_frequency = sp.sqrt(local_dispersion)
    local_velocity = sp.simplify(
        sp.diff(local_frequency, local_wave_number),
    )
    kinetic_rate_squared = sp.factor(
        1-local_velocity**2/c**2,
    )
    ray_phase_rate = sp.factor(
        field_rate*(local_frequency-local_velocity*local_wave_number),
    )
    phase_rate_squared = sp.factor(
        field_rate**2*mu**4/local_dispersion,
    )

    return {
        "dispersion_residual": sp.simplify(
            local_frequency_squared-local_dispersion.subs(
                local_wave_number, physical_wave_number,
            ),
        ),
        "kinetic_identity": sp.simplify(
            kinetic_rate_squared-mu**2/local_dispersion,
        ),
        "ray_phase_identity": sp.simplify(
            ray_phase_rate-field_rate*mu**2/local_frequency,
        ),
        "phase_rate_identity": sp.simplify(
            phase_rate_squared
            -mu**2*field_rate**2*kinetic_rate_squared,
        ),
        "coordinate_frequency_squared": coordinate_frequency_squared,
        "local_frequency_squared": local_frequency_squared,
        "local_velocity": local_velocity,
        "ray_phase_rate": ray_phase_rate,
        "field_rate": field_rate,
    }


def finite_state_boundaries():
    """Показать два нуля хода; закон роста энергии этим не определяется."""
    field_rate, kinetic_rate = sp.symbols(
        "s_theta s_v", nonnegative=True, finite=True,
    )
    observed_rate = field_rate*kinetic_rate
    return {
        "observed_rate": observed_rate,
        "field_boundary": observed_rate.subs(field_rate, 0),
        "kinetic_boundary": observed_rate.subs(kinetic_rate, 0),
        "exchange_residual": sp.simplify(
            observed_rate-observed_rate.xreplace({
                field_rate: kinetic_rate,
                kinetic_rate: field_rate,
            }),
        ),
    }


def tensor_trace_family():
    """Проверить центральную моду семейства следовых инвариантов Θ."""
    rate, deviation, kappa, trace_weight, link_weight = sp.symbols(
        "du dy kappa lambda C_0", real=True,
    )
    spatial_trace = rate+deviation
    quadratic = sp.expand(
        kappa*(
            rate**2+3*spatial_trace**2
            -trace_weight*(-rate+3*spatial_trace)**2
        )+link_weight*deviation**2
    )
    central = sp.factor(quadratic.subs(deviation, 0))
    mixed_coefficient = sp.diff(quadratic, rate, deviation)
    temporal_hessian_determinant = sp.factor(
        sp.hessian(quadratic.subs(trace_weight, 1), (rate, deviation)).det()
    )
    return {
        "quadratic": quadratic,
        "central": central,
        "mixed_coefficient": mixed_coefficient,
        "temporal_hessian_determinant": temporal_hessian_determinant,
        "decoupled_weight": sp.solve(mixed_coefficient, trace_weight)[0],
        "nonpropagating_weight": sp.solve(central, trace_weight)[0],
        "symbols": {
            "du": rate, "dy": deviation, "kappa": kappa,
            "lambda": trace_weight, "C_0": link_weight,
        },
    }


def constrained_tensor_seed():
    """Линейное зерно действия: потоковая связь без свободной моды u."""
    rate_t, shift_div, gradient_sq, laplacian = sp.symbols(
        "u_t div_b grad_u_sq laplace_u", real=True,
    )
    kappa, c, mass_density, trace_weight, link_weight = sp.symbols(
        "kappa c rho_m lambda_t C_0", real=True,
    )
    temporal = sp.expand(
        kappa*(
            4*(1-trace_weight)*rate_t**2
            +(-2+4*trace_weight)*rate_t*shift_div
            +(1-trace_weight)*shift_div**2
        )+link_weight*shift_div**2/9
    )
    constrained_temporal = temporal.subs({trace_weight: 1, link_weight: 0})
    spatial = -2*kappa*c**2*gradient_sq
    return {
        "temporal": temporal,
        "constrained_temporal": constrained_temporal,
        "shift_equation": sp.diff(constrained_temporal, shift_div),
        "spatial": spatial,
        "static_equation": mass_density*c**2+4*kappa*c**2*laplacian,
        "newton_coefficient": sp.solve(
            sp.Eq(1/(4*kappa), 4*sp.pi*sp.Symbol("G")/c**2), kappa,
        )[0],
        "symbols": {
            "u_t": rate_t, "div_b": shift_div,
            "grad_u_sq": gradient_sq, "laplace_u": laplacian,
            "kappa": kappa, "c": c, "rho_m": mass_density,
        },
    }


def spherical_central_action_candidate():
    """Сократить раздельные инварианты Θ на центральную сферическую ветвь."""
    radius, u, u_t, u_r, shift, shift_r, kappa, c, mu = sp.symbols(
        "r u u_t u_r b b_r kappa c mu", real=True,
    )
    transported_u = u_t-shift*u_r
    radial_rate = transported_u-shift_r
    angular_rate = transported_u-shift/radius
    trace_rate = -transported_u+radial_rate+2*angular_rate
    time_invariant = sp.factor(
        kappa*(
            transported_u**2+radial_rate**2+2*angular_rate**2
            -trace_rate**2
        )
    )
    temporal_shell = radius**2*sp.exp(4*u)*time_invariant
    spatial_shell = -2*kappa*c**2*radius**2*u_r**2
    rho, rho_t, rho_r, phi_t, phi_r = sp.symbols(
        "rho rho_t rho_r phi_t phi_r", real=True,
    )
    transported_rho = rho_t-shift*rho_r
    transported_phi = phi_t-shift*phi_r
    matter = (
        sp.exp(4*u)*(transported_rho**2+rho**2*transported_phi**2)/2
        -c**2*(rho_r**2+rho**2*phi_r**2)/2
        -sp.exp(2*u)*sp.Function("W")(rho)
    )
    phase_momentum = sp.diff(matter, phi_t)
    theta_sources = {"u": sp.diff(matter, u), "b": sp.diff(matter, shift)}
    reciprocity = {
        name: sp.simplify(
            sp.diff(source, phi_t)-sp.diff(phase_momentum, variable)
        )
        for name, source, variable in (
            ("u", theta_sources["u"], u),
            ("b", theta_sources["b"], shift),
        )
    }


    static_u = sp.Function("u")(radius)
    static_shell = spatial_shell.subs(u_r, sp.diff(static_u, radius))
    static_equation = sp.diff(
        sp.diff(static_shell, sp.diff(static_u, radius)), radius
    )
    mass_length, impact, path = sp.symbols(
        "a R_perp z", positive=True,
    )
    weak_bending = sp.integrate(
        2*mass_length*impact/(impact**2+path**2)**sp.Rational(3, 2),
        (path, -sp.oo, sp.oo),
    )
    compactness = sp.Symbol("x", real=True)
    candidate_clock = sp.exp(-compactness)
    reference_clock = (1-compactness/2)/(1+compactness/2)
    candidate_light = sp.exp(-2*compactness)
    reference_light = (1-compactness/2)/(1+compactness/2)**3
    u_tr = sp.Symbol("u_tr", real=True)
    total_shell = temporal_shell+spatial_shell+radius**2*matter
    zero_shift = {shift: 0, shift_r: 0}
    shift_direct = sp.diff(total_shell, shift).subs(zero_shift)
    shift_gradient = sp.diff(total_shell, shift_r).subs(zero_shift)
    radial_derivative = (
        sp.diff(shift_gradient, radius)
        +u_r*sp.diff(shift_gradient, u)
        +u_tr*sp.diff(shift_gradient, u_t)
    )
    zero_shift_constraint = sp.factor(shift_direct-radial_derivative)
    return {
        "time_invariant": time_invariant,
        "temporal_shell": temporal_shell,
        "u_time_hessian": sp.diff(temporal_shell, u_t, u_t),
        "spatial_shell": spatial_shell,
        "matter": matter,
        "theta_sources": theta_sources,
        "phase_momentum": phase_momentum,
        "reciprocity": reciprocity,
        "static_equation": sp.factor(static_equation),
        "rest_frequency": mu*sp.exp(-u),
        "radial_light_speed": c*sp.exp(-2*u),
        "weak_bending": weak_bending,
        "clock_reference_difference": sp.series(
            candidate_clock-reference_clock, compactness, 0, 5,
        ),
        "light_reference_difference": sp.series(
            candidate_light-reference_light, compactness, 0, 4,
        ),
        "zero_shift_constraint": zero_shift_constraint,
        "u_tr": u_tr,
        "bending_symbols": {"a": mass_length, "R_perp": impact},
        "symbols": {
            "r": radius, "u": u, "u_t": u_t, "u_r": u_r,
            "b": shift, "b_r": shift_r, "kappa": kappa, "c": c,
            "mu": mu, "rho": rho, "rho_t": rho_t, "rho_r": rho_r,
            "phi_t": phi_t, "phi_r": phi_r,
        },
    }


def exterior_relation_inside_matter():
    """Проверить цену продолжения вакуумной связи f+p=2 внутрь звезды."""
    s, energy, pressure = sp.symbols(
        "s epsilon P", positive=True, finite=True,
    )
    central_difference = (1-s)/(1+s)
    sum_source = -central_difference*energy + 3*(1-central_difference)*pressure
    required_pressure = sp.solve(sum_source, pressure)[0]
    return {
        "sum_source": sp.factor(sum_source),
        "required_pressure": sp.factor(required_pressure),
        "surface_source": sp.factor(sum_source.subs(pressure, 0)),
        "symbols": {"s": s, "epsilon": energy, "P": pressure},
    }


def tensor_external_deviation():
    """Восстановить внешнюю разность компонент Θ по ходу часов и света."""
    u = sp.symbols("u", real=True, finite=True)
    s = sp.exp(-u)
    spatial_rate = 2*sp.log(2/(1+s))
    deviation = spatial_rate-u
    equivalent = -2*sp.log(sp.cosh(u/2))
    light_speed = sp.simplify(s*sp.exp(-spatial_rate))
    reference = s*(1+s)**2/4
    radius, charge = sp.symbols("r a", positive=True, finite=True)
    weak_u = charge/radius
    weak_y = -weak_u**2/4
    laplacian_y = sp.diff(weak_y, radius, 2)+2*sp.diff(weak_y, radius)/radius
    weak_source_ratio = sp.simplify(-laplacian_y/sp.diff(weak_u, radius)**2)
    return {
        "deviation_identity": sp.simplify(sp.exp(deviation-equivalent)-1),
        "weak_deviation": sp.series(deviation, u, 0, 5),
        "light_residual": sp.simplify(light_speed-reference),
        "weak_source_ratio": weak_source_ratio,
        "symbols": {"u": u, "s": s},
    }


def unlocked_tensor_vacuum_mode():
    """Проверить потоковую связь и остаточную волну второй компоненты Θ."""
    r, kappa, link = sp.symbols("r kappa C_0", positive=True, finite=True)
    u_t, y_t, shift, shift_r = sp.symbols("U V b b_r", real=True)
    combined_r = sp.symbols("W_r", real=True)
    radial_rate = u_t+y_t-shift_r
    angular_rate = u_t+y_t-shift/r
    trace_rate = -u_t+radial_rate+2*angular_rate
    shell = r**2*(
        kappa*(u_t**2+radial_rate**2+2*angular_rate**2-trace_rate**2)
        +link*y_t**2
    )
    combined = u_t+2*y_t
    reduced = r**2*(
        -6*kappa*u_t*y_t+(link-6*kappa)*y_t**2
        -2*kappa*shift*combined_r
    )
    boundary_derivative = 2*kappa*(
        2*r*shift*combined+r**2*shift_r*combined
        +r**2*shift*combined_r-shift**2-2*r*shift*shift_r
    )
    temporal_coefficient = sp.simplify(
        reduced.subs({shift: 0, u_t: -2*y_t})/(r**2*y_t**2)
    )
    spatial_coefficient = 8*kappa+link-3*kappa/2
    return {
        "boundary_residual": sp.simplify(shell-reduced-boundary_derivative),
        "temporal_coefficient": temporal_coefficient,
        "spatial_coefficient": spatial_coefficient,
        "speed_ratio_squared": sp.simplify(spatial_coefficient/temporal_coefficient),
        "symbols": {"kappa": kappa, "C_0": link},
    }


def split_tensor_link_condition():
    """Найти вырождение времени при положительном градиенте второй компоненты."""
    kappa = sp.symbols("kappa", positive=True, finite=True)
    temporal_link, spatial_link = sp.symbols(
        "C_0t C_0x", real=True, finite=True,
    )
    temporal_weight = temporal_link+6*kappa
    spatial_weight = spatial_link+sp.Rational(13, 2)*kappa
    return {
        "zero_time_link": sp.solve(temporal_weight, temporal_link)[0],
        "spatial_weight": spatial_weight,
        "zero_time_residual": sp.simplify(
            temporal_weight.subs(temporal_link, -6*kappa)
        ),
        "symbols": {"kappa": kappa, "C_0t": temporal_link, "C_0x": spatial_link},
    }


def vacuum_time_direction_obstruction():
    """В однородном вакууме Θ=I нет ненулевой оси, общей для SO(4)."""
    components = sp.symbols("n0:4", real=True)
    direction = sp.Matrix(components)
    rotations = (
        sp.diag(-1, -1, 1, 1),
        sp.diag(-1, 1, -1, 1),
        sp.diag(-1, 1, 1, -1),
    )
    fixed_conditions = [
        value for rotation in rotations for value in rotation*direction-direction
    ]
    fixed_vectors = sp.solve(fixed_conditions, components, dict=True)
    weights = sp.symbols("theta0:4", positive=True, finite=True)
    covector = sp.Matrix(sp.symbols("k0:4", real=True))
    inverse_theta = sp.diag(*(1/weight for weight in weights))
    phase_norm = (covector.T*inverse_theta*covector)[0]
    reflected_inverse = (
        inverse_theta
        -2*inverse_theta*covector*covector.T*inverse_theta/phase_norm
    )
    multiplier = sp.Symbol("lambda", real=True)
    normalization_variation = 2*multiplier*inverse_theta*direction
    return {
        "fixed_vacuum_directions": fixed_vectors,
        "normalization_variation": normalization_variation,
        "phase_timelike_residual": sp.simplify(
            (covector.T*reflected_inverse*covector)[0]+phase_norm
        ),
        "self_selected_phase_lagrangian": sp.simplify(
            -(covector.T*reflected_inverse*covector)[0]/2
        ),
        "self_selected_principal_symbol": inverse_theta,
    }


def orientation_energy_flux_result():
    """Поворот оси Θ и чётный по заряду источник от фазовой энергии."""
    angle = sp.Symbol("alpha", real=True, finite=True)
    phase_time, phase_radius = sp.symbols("k_t k_r", real=True, finite=True)
    axis = sp.Matrix([sp.cos(angle), sp.sin(angle)])
    euclidean_theta = sp.eye(2)
    reflected = euclidean_theta-2*axis*axis.T
    outward_slope = sp.tan(sp.pi/4+angle)
    null_polynomial = (
        reflected[0, 0]
        +2*reflected[0, 1]*outward_slope
        +reflected[1, 1]*outward_slope**2
    )
    phase_gradient = sp.Matrix([phase_time, phase_radius])
    phase_lagrangian = -(phase_gradient.T*reflected*phase_gradient)[0]/2
    orientation_source = sp.diff(phase_lagrangian, angle)
    stiffness, angle_time, angle_radius = sp.symbols(
        "kappa alpha_t alpha_r", positive=True, finite=True,
    )
    angle_gradient = sp.Matrix([angle_time, angle_radius])
    orientation_lagrangian = -stiffness*(
        angle_gradient.T*reflected*angle_gradient
    )[0]/2
    homogeneous_energy = sp.factor(
        angle_time*sp.diff(orientation_lagrangian, angle_time)
        -orientation_lagrangian
    ).subs(angle_radius, 0)
    return {
        "axis_norm_residual": sp.trigsimp((axis.T*axis)[0]-1),
        "reflected_determinant": sp.trigsimp(reflected.det()),
        "outward_null_residual": sp.trigsimp(null_polynomial),
        "outward_stall_limit": sp.limit(
            outward_slope, angle, -sp.pi/4, dir="+"
        ),
        "orientation_source_at_reference_axis": sp.simplify(
            orientation_source.subs(angle, 0)
        ),
        "orientation_source_conjugation_residual": sp.trigsimp(
            orientation_source.subs({
                phase_time: -phase_time,
                phase_radius: -phase_radius,
            })-orientation_source
        ),
        "static_rest_source": sp.simplify(
            orientation_source.subs({angle: 0, phase_radius: 0})
        ),
        "orientation_lagrangian_at_vacuum": sp.simplify(
            orientation_lagrangian.subs(angle, 0)
        ),
        "homogeneous_orientation_energy": sp.trigsimp(homogeneous_energy),
        "kinetic_weight_at_limit": sp.trigsimp(
            sp.diff(orientation_lagrangian, angle_time, 2)
            .subs({angle: -sp.pi/4, angle_radius: 0})
        ),
    }


def coordinate_shift_does_not_rotate_theta():
    """Смешанная компонента и нулевой наклон возможны в плоском вакууме."""
    drift = sp.Symbol("v", real=True)
    old_theta = sp.eye(2)
    old_axis = sp.Matrix([1, 0])
    old_reflection = old_theta-2*old_axis*old_axis.T
    old_from_new = sp.Matrix([[1, 0], [-drift, 1]])
    new_theta = old_from_new.T*old_theta*old_from_new
    new_axis = old_from_new.T*old_axis
    new_reflection = new_theta-2*new_axis*new_axis.T
    outgoing_tangent = sp.Matrix([1, 1+drift])
    return {
        "mixed_component": new_theta[0, 1],
        "theta_determinant": sp.factor(new_theta.det()),
        "unchanged_axis": new_axis,
        "reflected_transformation_residual": sp.simplify(
            new_reflection-old_from_new.T*old_reflection*old_from_new
        ),
        "outgoing_null_residual": sp.factor(
            (outgoing_tangent.T*new_reflection*outgoing_tangent)[0]
        ),
        "zero_coordinate_slope_at_drift_minus_one": (
            1+drift
        ).subs(drift, -1),
    }


def outgoing_area_growth_identity():
    """Проверить признак роста площадного радиуса без выбора радиальной метки."""
    rate, radial_scale, transport, c = sp.symbols(
        "s L w c", positive=True, finite=True,
    )
    radius_t, radius_r = sp.symbols("R_t R_r", real=True)
    causal = sp.Matrix([
        [-rate**2*c**2+radial_scale**2*transport**2,
         radial_scale**2*transport],
        [radial_scale**2*transport, radial_scale**2],
    ])
    radius_gradient = sp.Matrix([radius_t, radius_r])
    material_radius_speed = (radius_t-transport*radius_r)/rate
    radial_response = radius_r/radial_scale
    outgoing = material_radius_speed+c*radial_response
    ingoing = material_radius_speed-c*radial_response
    radius_norm = (
        radius_gradient.T*causal.inv()*radius_gradient
    )[0]
    return {
        "areal_norm_residual": sp.factor(
            radius_norm-(radial_response**2-material_radius_speed**2/c**2)
        ),
        "null_product_residual": sp.factor(
            radius_norm+outgoing*ingoing/c**2
        ),
        "outgoing_area_growth": outgoing,
    }


if __name__ == "__main__":
    print("Фазовый вывод:", phase_rate_factorization())
    print("Две границы:", finite_state_boundaries())
