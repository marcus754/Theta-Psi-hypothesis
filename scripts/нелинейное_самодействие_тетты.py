"""Нелинейное самодействие тензора распространения, полученного из Θ."""
import sympy as sp


def first_order_closure():
    """Кубическое замыкание свободного действия в первом порядке."""
    background, response, derivative_connection, connection_squared = sp.symbols(
        'eta h dGamma Gamma2', real=True)
    free = response*derivative_connection+background*connection_squared
    cubic = response*connection_squared
    closed = (background+response)*(
        derivative_connection+connection_squared)
    boundary = background*derivative_connection
    return dict(
        background=background, response=response,
        derivative_connection=derivative_connection,
        connection_squared=connection_squared,
        free=free, cubic=cubic, closed=closed, boundary=boundary,
        closure_residual=sp.expand(closed-free-cubic-boundary),
    )


def isotropic_vacuum_solution():
    """Вывод сферической статической ветви из двух вакуумных уравнений."""
    radius, scale, rate_constant = sp.symbols('R a C_N', positive=True)
    psi = 1+scale/radius
    spatial_scale = psi**2
    spatial_laplace = sp.simplify(
        sp.diff(psi, radius, 2)+2*sp.diff(psi, radius)/radius)
    general_rate = 1-rate_constant/(radius+scale)
    rate_flux = sp.simplify(sp.diff(
        spatial_scale*radius**2*sp.diff(general_rate, radius), radius))
    logarithm = sp.log(spatial_scale)
    spatial_ricci_rr = sp.simplify(-2*(
        sp.diff(logarithm, radius, 2)+sp.diff(logarithm, radius)/radius))
    lapse_hessian_rr = sp.simplify(
        sp.diff(general_rate, radius, 2)
        -sp.diff(logarithm, radius)*sp.diff(general_rate, radius))
    radial_residual = sp.factor(
        spatial_ricci_rr-lapse_hessian_rr/general_rate)
    radial_numerator = sp.factor(sp.together(radial_residual).as_numer_denom()[0])
    required_rate_constant = sp.solve(
        sp.Eq(radial_numerator, 0), rate_constant)[0]
    rate = sp.factor(general_rate.subs(
        rate_constant, required_rate_constant))
    d = sp.simplify(spatial_scale**-2)
    u = -sp.log(rate)
    x = sp.log(d)/2
    weak_variable = sp.symbols('z', positive=True)
    weak_rate = sp.series(rate.subs(radius, 1/weak_variable),
                          weak_variable, 0, 4)
    weak_d = sp.series(d.subs(radius, 1/weak_variable),
                      weak_variable, 0, 4)
    return dict(
        radius=radius, scale=scale, rate_constant=rate_constant, psi=psi,
        spatial_scale=spatial_scale,
        spatial_laplace=spatial_laplace,
        general_rate=general_rate, rate_flux=rate_flux,
        spatial_ricci_rr=spatial_ricci_rr,
        lapse_hessian_rr=lapse_hessian_rr,
        radial_residual=radial_residual,
        radial_numerator=radial_numerator,
        required_rate_constant=required_rate_constant,
        rate=rate,
        d=d, u=u, x=x, weak_variable=weak_variable,
        weak_rate=weak_rate, weak_d=weak_d,
    )


def reduced_static_coefficient():
    """Приведение нелинейной плотности к единственной статической функции u."""
    u = sp.symbols('u', real=True)
    s = sp.exp(-u)
    spatial_scale = 4/(1+s)**2
    logarithm = sp.log(spatial_scale)
    s_prime = sp.diff(s, u)
    logarithm_prime = sp.diff(logarithm, u)
    # После удаления полной дивергенции N sqrt(gamma) R^(3).
    coefficient = sp.simplify(
        4*spatial_scale*s_prime*logarithm_prime
        +2*s*spatial_scale*logarithm_prime**2
    )
    required = sp.sech(u/2)**4
    ratio = sp.simplify(sp.trigsimp((coefficient/required).rewrite(sp.exp)))
    return dict(
        u=u, s=s, spatial_scale=spatial_scale,
        logarithm=logarithm, coefficient=coefficient,
        required=required, ratio=ratio,
    )


def normalization_match():
    """Связь общей тензорной и приведённой ньютоновской нормировок."""
    c, gravitation = sp.symbols('c G', positive=True)
    tensor_prefactor = c**4/(16*sp.pi*gravitation)
    reduced_shape_factor = -2
    reduced_gradient_prefactor = sp.simplify(
        tensor_prefactor*reduced_shape_factor)
    scalar_a = c**2/(4*sp.pi*gravitation)
    expected = -scalar_a*c**2/2
    return dict(
        c=c, gravitation=gravitation,
        tensor_prefactor=tensor_prefactor,
        reduced_shape_factor=reduced_shape_factor,
        reduced_gradient_prefactor=reduced_gradient_prefactor,
        scalar_a=scalar_a, expected=expected,
    )


def canonical_component_map():
    """Временной, смешанный и пространственный блоки P в каноническом разрезе."""
    s = sp.symbols('s', positive=True)
    d_1, d_2, d_3 = sp.symbols('d_1 d_2 d_3', positive=True)
    w = sp.Matrix(sp.symbols('w_1:4', real=True))
    d = sp.diag(d_1, d_2, d_3)
    spatial_inverse = d+w*w.T
    shift = s*w
    chi = sp.simplify((w.T*d.inv()*w)[0])
    determinant = sp.factor(spatial_inverse.det())
    expected_determinant = sp.factor(d.det()*(1+chi))
    return dict(
        s=s, d=d, w=w, lapse=s, shift=shift,
        spatial_inverse=spatial_inverse,
        chi=chi, determinant=determinant,
        expected_determinant=expected_determinant,
    )


def nonlinear_degree_count():
    """Канонический счёт степеней свободы нелинейного тензорного действия."""
    k_11, k_22, k_33, k_12, k_13, k_23 = sp.symbols(
        'k_11 k_22 k_33 k_12 k_13 k_23', real=True)
    spatial_velocities = sp.Matrix([
        k_11, k_22, k_33, k_12, k_13, k_23])
    k_matrix = sp.Matrix([
        [k_11, k_12, k_13],
        [k_12, k_22, k_23],
        [k_13, k_23, k_33],
    ])
    kinetic = sp.expand(sp.trace(k_matrix*k_matrix)-sp.trace(k_matrix)**2)
    spatial_hessian = sp.hessian(kinetic, spatial_velocities)
    full_hessian = sp.diag(sp.zeros(4), spatial_hessian)
    configuration_variables = sp.Integer(10)
    phase_variables = 2*configuration_variables
    primary_constraints = sp.Integer(4)
    secondary_constraints = sp.Integer(4)
    first_class_constraints = primary_constraints+secondary_constraints
    physical_phase_variables = (
        phase_variables-2*first_class_constraints)
    physical_configuration_variables = physical_phase_variables/2
    return dict(
        configuration_variables=configuration_variables,
        kinetic=kinetic, spatial_hessian=spatial_hessian,
        spatial_hessian_rank=spatial_hessian.rank(),
        full_hessian=full_hessian,
        full_hessian_rank=full_hessian.rank(),
        primary_nullity=configuration_variables-full_hessian.rank(),
        phase_variables=phase_variables,
        primary_constraints=primary_constraints,
        secondary_constraints=secondary_constraints,
        first_class_constraints=first_class_constraints,
        physical_phase_variables=physical_phase_variables,
        physical_configuration_variables=physical_configuration_variables,
    )


def external_time_asymptote():
    """Замедление радиального сигнала у формальной границы статического эталона."""
    radius, scale, c, epsilon = sp.symbols('R a c epsilon', positive=True)
    rate = (radius-scale)/(radius+scale)
    spatial_scale = (1+scale/radius)**2
    coordinate_speed = sp.simplify(c*rate/spatial_scale)
    boundary_slope = sp.simplify(sp.limit(
        coordinate_speed.subs(radius, scale+epsilon)/epsilon,
        epsilon, 0, dir='+'))
    leading_time_integrand = sp.simplify(1/(boundary_slope*epsilon))
    cutoff, outer = sp.symbols('epsilon_0 epsilon_1', positive=True)
    travel_time = sp.integrate(
        leading_time_integrand, (epsilon, cutoff, outer))
    divergent_limit = sp.limit(travel_time, cutoff, 0, dir='+')
    return dict(
        radius=radius, scale=scale, c=c, epsilon=epsilon,
        rate=rate, spatial_scale=spatial_scale,
        coordinate_speed=coordinate_speed,
        boundary_slope=boundary_slope,
        leading_time_integrand=leading_time_integrand,
        cutoff=cutoff, outer=outer, travel_time=travel_time,
        divergent_limit=divergent_limit,
    )


if __name__ == '__main__':
    solution = isotropic_vacuum_solution()
    print('Статический ход:', solution['rate'])
    print('Статическое преломление:', solution['d'])
    reduced = reduced_static_coefficient()
    print('Отношение приведённого коэффициента к C(u):', reduced['ratio'])
