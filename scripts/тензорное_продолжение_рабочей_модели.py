"""Дешёвый отбор линейного тензорного продолжения Θ."""
import sympy as sp


def propagation_tensor_map():
    """Тензор распространения, однозначно следующий из s, D и w."""
    s, c, omega = sp.symbols('s c omega', positive=True)
    d_1, d_2, d_3 = sp.symbols('d_1 d_2 d_3', positive=True)
    w = sp.Matrix(sp.symbols('w_1:4', real=True))
    k = sp.Matrix(sp.symbols('k_1:4', real=True))
    velocity = sp.Matrix(sp.symbols('v_1:4', real=True))
    d = sp.diag(d_1, d_2, d_3)
    propagation = sp.BlockMatrix([
        [sp.Matrix([[-1/s**2]]), w.T/s],
        [w/s, d],
    ]).as_explicit()
    covariant = sp.simplify(propagation.inv())
    covector = sp.Matrix([-omega/c, *k])
    dispersion = sp.factor(
        -s**2*c**2*(covector.T*propagation*covector)[0])
    expected_dispersion = (
        omega**2+2*s*c*w.dot(k)*omega-s**2*c**2*(k.T*d*k)[0]
    )
    process_vector = sp.Matrix([1, *(velocity/c)])
    rate_from_propagation = sp.factor(
        -(process_vector.T*covariant*process_vector)[0])
    f = d+w*w.T
    expected_rate = sp.factor(
        s**2-((velocity+s*c*w).T*f.inv()
              *(velocity+s*c*w))[0]/c**2
    )
    chi = sp.factor((w.T*d.inv()*w)[0])
    schur = sp.factor(-1/s**2-(w.T*d.inv()*w)[0]/s**2)
    determinant = sp.factor(propagation.det())
    return dict(
        s=s, c=c, omega=omega, d=d, w=w, k=k, velocity=velocity,
        propagation=propagation, covariant=covariant,
        dispersion=dispersion, expected_dispersion=expected_dispersion,
        rate_from_propagation=rate_from_propagation,
        expected_rate=expected_rate, chi=chi,
        schur=schur, determinant=determinant,
    )


def propagation_map_jacobian():
    """Обратимость десятикомпонентного отображения Θ в P при s>0."""
    s = sp.symbols('s', positive=True)
    w_1, w_2, w_3 = sp.symbols('w_1 w_2 w_3', real=True)
    d_11, d_22, d_33, d_12, d_13, d_23 = sp.symbols(
        'd_11 d_22 d_33 d_12 d_13 d_23', real=True)
    inputs = sp.Matrix([
        s, w_1, w_2, w_3,
        d_11, d_22, d_33, d_12, d_13, d_23,
    ])
    outputs = sp.Matrix([
        -s**-2, w_1/s, w_2/s, w_3/s,
        d_11, d_22, d_33, d_12, d_13, d_23,
    ])
    jacobian = outputs.jacobian(inputs)
    determinant = sp.factor(jacobian.det())
    inverse = dict(
        s='(-P00)^(-1/2)',
        w_i='s P0i',
        d_ij='Pij',
    )
    return dict(
        s=s, inputs=inputs, outputs=outputs,
        jacobian=jacobian, determinant=determinant,
        inverse=inverse,
    )


def density_map_variation():
    """Обратимость перехода P к его плотностной форме в четырёх измерениях."""
    scale = sp.symbols('lambda', positive=True)
    dimension = sp.Integer(4)
    trace_scaling = sp.simplify(
        scale*scale**(-dimension/sp.Integer(2)))
    trace_eigenvalue = sp.diff(trace_scaling, scale).subs(scale, 1)
    traceless_eigenvalue = sp.Integer(1)
    return dict(
        scale=scale, dimension=dimension,
        trace_scaling=trace_scaling,
        trace_eigenvalue=trace_eigenvalue,
        traceless_eigenvalue=traceless_eigenvalue,
    )


def constrained_isotropic_embedding():
    """След D задаётся u; отдельного изотропного поля x нет."""
    u = sp.symbols('u', real=True)
    s = sp.exp(-u)
    d = ((1+s)/2)**4
    x = sp.log(d)/2
    linear_d = sp.series(d, u, 0, 3)
    return dict(u=u, s=s, d=d, x=x, linear_d=linear_d)


def naive_mode_count():
    """Ранг прямой положительной кинетики u, Y и w около вакуума."""
    a_u, a_y, a_w = sp.symbols('A_u A_Y A_w', positive=True)
    full = sp.diag(a_u, *([a_y]*5), *([a_w]*3))
    without_vector_velocity = sp.diag(a_u, *([a_y]*5), 0, 0, 0)
    return dict(
        full=full,
        without_vector_velocity=without_vector_velocity,
        full_rank=full.rank(),
        reduced_rank=without_vector_velocity.rank(),
    )


def local_redundancy_conditions():
    """Условия тождественного исчезновения дивергенции линейного оператора."""
    a, b, c, d, e = sp.symbols('a b c d e', real=True)
    # E_mn = a k²h_mn + b(k_m v_n+k_n v_m) + c k_m k_n h
    #        + d eta_mn k²h + e eta_mn q.
    # Его дивергенция раскладывается по независимым v_n, q и h.
    divergence_coefficients = sp.Matrix([a+b, b+e, c+d])
    divergence_solution = sp.solve(
        list(divergence_coefficients), (b, d, e), dict=True)[0]
    # Обращение оператора в нуль на h_mn=k_m xi_n+k_n xi_m
    # дополнительно требует c=a.
    pure_redundancy_coefficients = sp.Matrix([
        2*(c-a), 2*(a-c),
    ])
    complete_solution = dict(divergence_solution)
    complete_solution[c] = a
    return dict(
        a=a, b=b, c=c, d=d, e=e,
        divergence_coefficients=divergence_coefficients,
        divergence_solution=divergence_solution,
        pure_redundancy_coefficients=pure_redundancy_coefficients,
        complete_solution=complete_solution,
    )


def pure_redundancy_operator_check():
    """Прямая четырёхмерная проверка оператора на избыточном возмущении."""
    components_k = sp.symbols('k0:4', real=True)
    components_xi = sp.symbols('xi0:4', real=True)
    eta = sp.diag(-1, 1, 1, 1)
    k_cov = sp.Matrix(components_k)
    xi_cov = sp.Matrix(components_xi)
    k_up = eta*k_cov
    h = k_cov*xi_cov.T+xi_cov*k_cov.T
    trace = sp.trace(eta*h)
    divergence = h.T*k_up
    double_divergence = sp.simplify((k_up.T*h*k_up)[0])
    k_squared = sp.simplify((k_up.T*k_cov)[0])
    operator = sp.zeros(4)
    for row in range(4):
        for column in range(4):
            operator[row, column] = sp.expand(
                k_squared*h[row, column]
                -k_cov[row]*divergence[column]
                -k_cov[column]*divergence[row]
                +k_cov[row]*k_cov[column]*trace
                -eta[row, column]*k_squared*trace
                +eta[row, column]*double_divergence
            )
    residual = operator.applyfunc(sp.simplify)
    return dict(
        eta=eta, k_cov=k_cov, xi_cov=xi_cov, h=h,
        operator=operator, residual=residual,
    )


def static_source_relation():
    """Отношение временного и изотропного откликов вне покоящегося источника."""
    time_amplitude, space_amplitude, wave_number = sp.symbols(
        'a_t a_s k', real=True)
    # Для h00=a_t Phi, hij=a_s Phi delta_ij и статического k вдоль z
    # единственный независимый поперечный пространственный компонент равен:
    equation_11 = wave_number**2*(time_amplitude-space_amplitude)
    vacuum_solution = sp.solve(
        sp.Eq(equation_11, 0), space_amplitude)[0]
    u, x = sp.symbols('u x', real=True)
    mapping = {time_amplitude: 2*u, space_amplitude: -2*x}
    theta_relation = sp.solve(
        sp.Eq(equation_11.subs(mapping), 0), x)[0]
    return dict(
        time_amplitude=time_amplitude,
        space_amplitude=space_amplitude,
        wave_number=wave_number,
        equation_11=equation_11,
        vacuum_solution=vacuum_solution,
        u=u, x=x, mapping=mapping,
        theta_relation=theta_relation,
    )


def transverse_wave_reduction():
    """Оставшиеся компоненты волны после связей и локальной избыточности."""
    plus, cross = sp.symbols('h_plus h_cross', real=True)
    wave = sp.Matrix([
        [plus, cross, 0],
        [cross, -plus, 0],
        [0, 0, 0],
    ])
    direction = sp.Matrix([0, 0, 1])
    return dict(
        plus=plus, cross=cross, wave=wave, direction=direction,
        transverse=wave*direction,
        trace=sp.trace(wave),
        component_count=len(wave.free_symbols),
    )


def conserved_source_coupling():
    """Изменение связи h_mn T^mn при локальной избыточности."""
    xi, source_divergence = sp.symbols('xi div_T', real=True)
    integrated_change = -2*xi*source_divergence
    conserved = integrated_change.subs(source_divergence, 0)
    return dict(
        xi=xi, source_divergence=source_divergence,
        integrated_change=integrated_change, conserved=conserved,
    )


def positive_tensor_relabeling():
    """Положительность и измеряемая квадратичная форма при смене описания."""
    theta_1, theta_2, shear = sp.symbols(
        'theta_1 theta_2 shear', positive=True)
    z_1, z_2 = sp.symbols('z_1 z_2', real=True)
    theta = sp.diag(theta_1, theta_2)
    change = sp.Matrix([[1, shear], [0, 1]])
    transformed_theta = change.T*theta*change
    z = sp.Matrix([z_1, z_2])
    transformed_z = change.inv()*z
    invariant = sp.simplify(
        (transformed_z.T*transformed_theta*transformed_z)[0]
        -(z.T*theta*z)[0]
    )
    determinant = sp.factor(transformed_theta.det())
    return dict(
        theta_1=theta_1, theta_2=theta_2, theta=theta,
        change=change, transformed_theta=transformed_theta,
        z=z, transformed_z=transformed_z,
        invariant=invariant, determinant=determinant,
    )


def combined_rate_redundancy():
    """Совместное изменение полевой и скоростной нагрузки сохраняет темп."""
    u, motion_load, change = sp.symbols('u b delta', real=True)
    rate = sp.exp(-(u+motion_load))
    transformed = rate.subs(
        {u: u+change, motion_load: motion_load-change},
        simultaneous=True,
    )
    return dict(
        u=u, motion_load=motion_load, change=change,
        rate=rate, transformed=transformed,
    )


def standalone_scalar_variation():
    """Отдельные V(u) и C(u) не сохраняют линейную локальную избыточность."""
    u, change, gradient_sq = sp.symbols('u delta grad_u_sq', real=True)
    potential = sp.Function('V')(u)
    coefficient = sp.Function('C')(u)
    potential_change = sp.diff(potential, u)*change
    gradient_change = sp.diff(coefficient, u)*gradient_sq*change
    constant_solution = sp.dsolve(sp.Eq(sp.diff(sp.Function('f')(u), u), 0))
    return dict(
        u=u, change=change, gradient_sq=gradient_sq,
        potential=potential, coefficient=coefficient,
        potential_change=potential_change,
        gradient_change=gradient_change,
        constant_solution=constant_solution,
    )


if __name__ == '__main__':
    count = naive_mode_count()
    print('Ранг прямой кинетики:', count['full_rank'])
    symmetry = local_redundancy_conditions()
    print('Коэффициенты тензорного оператора:', symmetry['complete_solution'])
    static = static_source_relation()
    print('Слабая статическая связь:', static['theta_relation'])
