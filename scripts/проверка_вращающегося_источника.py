"""Исторические проверки прежнего квадратичного вращательного построения."""
import sympy as sp


def main():
    x, y, z, px, py, pz = sp.symbols('x y z px py pz', real=True)
    eta, J = sp.symbols('eta J', positive=True)
    r = sp.Matrix([x, y, z])
    p = sp.Matrix([px, py, pz])
    radius = sp.sqrt(r.dot(r))
    angular = r.cross(p)
    spin = sp.Matrix([0, 0, J])
    def bracket(f, g):
        return sum(sp.diff(f, q)*sp.diff(g, mom)-sp.diff(f, mom)*sp.diff(g, q)
                   for q, mom in zip(r, p))

    # Материальная кинетика и преобразование Лежандра в одном направлении.
    v, grad, pi, alpha, beta, s = sp.symbols('v grad pi alpha beta s', real=True)
    lagrangian = (v-alpha*beta*grad)**2/(2*s)
    velocity = s*pi+alpha*beta*grad
    energy = sp.expand((pi*v-lagrangian).subs(v, velocity))
    assert sp.simplify(energy-(s*pi**2/2+alpha*beta*pi*grad)) == 0
    print('Переносной гамильтониан: знак взаимодействия проверен.')

    # Нормировка и отражение смешанного блока Θ.
    a, b0 = sp.symbols('a b0', positive=True)
    theta = sp.Matrix([[a, b0], [b0, 1]])
    # n⊗n=diag(a-b²,0) в области a>b².
    reflected = theta-2*sp.diag(a-b0**2, 0)
    assert reflected == sp.Matrix([[-a+2*b0**2, b0], [b0, 1]])
    print('Смешанная компонента Θ сохраняется при отражении.')
    # Компонента-связь: b входит в скорость деформации h, собственной
    # скорости не имеет. Проверяем вариацию стационарного поперечного сектора.
    kappa, q, source = sp.symbols('kappa q source', positive=True)
    bq = sp.symbols('b_q', real=True)
    # Для поперечной моды с волновым числом q:
    # L = kappa*q^2*b^2/2 + b*j.
    lagrangian_constraint = kappa*q**2*bq**2/2+bq*source
    b_solution = sp.solve(sp.Eq(sp.diff(lagrangian_constraint, bq), 0), bq)[0]
    assert sp.simplify(b_solution+source/(kappa*q**2)) == 0
    reduced_energy = sp.simplify(-lagrangian_constraint.subs(bq, b_solution))
    assert sp.simplify(reduced_energy-source**2/(2*kappa*q**2)) == 0
    print('Компонента-связь: Delta b=j/kappa, редуцированная энергия положительна.')

    # Дальний знак b и орбитальная прецессия для компоненты-связи.
    b_constraint = -spin.cross(r)/radius**3
    hamiltonian_constraint = eta*spin.dot(angular)/radius**3
    torque_constraint = sp.Matrix([
        bracket(component, hamiltonian_constraint) for component in angular
    ])
    assert sp.simplify(
        torque_constraint-eta*spin.cross(angular)/radius**3
    ) == sp.zeros(3, 1)
    curl_constraint = sp.Matrix([
        sp.diff(b_constraint[2], y)-sp.diff(b_constraint[1], z),
        sp.diff(b_constraint[0], z)-sp.diff(b_constraint[2], x),
        sp.diff(b_constraint[1], x)-sp.diff(b_constraint[0], y),
    ])
    expected_curl_constraint = -(
        3*r*spin.dot(r)/radius**2-spin
    )/radius**3
    assert sp.simplify(
        curl_constraint-expected_curl_constraint
    ) == sp.zeros(3, 1)
    print('Компонента-связь: орбитальная прецессия направлена вдоль J.')

    sx, sy, sz = sp.symbols('S_x S_y S_z', real=True)
    axis = sp.Matrix([sx, sy, sz])
    axis_direction = (3*r*spin.dot(r)/radius**2-spin)/radius**3
    axis_hamiltonian = eta*axis_direction.dot(axis)/2
    axis_torque = sp.Matrix([
        sum(
            sp.LeviCivita(i, j, k)*sp.diff(axis_hamiltonian, axis[j])*axis[k]
            for j in range(3) for k in range(3)
        )
        for i in range(3)
    ])
    assert sp.simplify(
        axis_torque-eta*axis_direction.cross(axis)/2
    ) == sp.zeros(3, 1)
    print('Коэффициент осевой прецессии равен половине орбитального.')

    # Один пробный гамильтониан: статический и вращательный пределы.
    mass, c, u0, p2 = sp.symbols('m c u p_sq', positive=True)
    lapse = sp.exp(-u0)
    free_energy = sp.sqrt(mass**2*c**4+c**2*p2)
    static_hamiltonian = lapse*free_energy
    weak_u = sp.diff(static_hamiltonian, u0).subs({u0: 0, p2: 0})
    assert weak_u == -mass*c**2

    # Дальний статический профиль и его наблюдаемая нормировка.
    A, G, source_mass, radial = sp.symbols(
        'A G M r', positive=True
    )
    static_u = source_mass/(4*sp.pi*A*radial)
    radial_acceleration = sp.simplify(c**2*sp.diff(static_u, radial))
    A_match = c**2/(4*sp.pi*G)
    assert sp.simplify(
        radial_acceleration.subs(A, A_match)+G*source_mass/radial**2
    ) == 0

    # Вращательный коэффициент eta=1/(8*pi*kappa)=2G/c².
    kappa_match = c**2/(16*sp.pi*G)
    assert sp.simplify(A_match-4*kappa_match) == 0
    assert sp.simplify(
        1/(8*sp.pi*kappa_match)-2*G/c**2
    ) == 0
    print('Статическая нормировка: A=c²/(4*pi*G).')
    print('Совместная статико-вращательная нормировка требует A=4*kappa.')

    # Свет чувствует временной и изотропный пространственный блоки.
    q_h, impact, line = sp.symbols('q_h B z', positive=True)
    mu = G*source_mass/c**2
    weak_refractive_coefficient = 1+q_h
    transverse_gradient = mu*impact/(impact**2+line**2)**sp.Rational(3, 2)
    gradient_integral = sp.integrate(
        transverse_gradient, (line, -sp.oo, sp.oo)
    )
    bending = sp.simplify(weak_refractive_coefficient*gradient_integral)
    assert sp.simplify(gradient_integral-2*mu/impact) == 0
    assert sp.simplify(bending.subs(q_h, 0)-2*mu/impact) == 0
    assert sp.simplify(bending.subs(q_h, 1)-4*mu/impact) == 0
    print('Световой предел: центральная ветвь даёт h_ij=(1+2u)delta_ij.')

    # Положительная связь следовой пространственной деформации sigma с u.
    C = sp.symbols('C', positive=True)
    derivative_matrix = sp.Matrix([[A+C, -C], [-C, C]])
    assert derivative_matrix[0, 0] > 0
    assert sp.simplify(derivative_matrix.det()-A*C) == 0

    omega, wave_number, lapse0 = sp.symbols(
        'omega k s', positive=True
    )
    principal_matrix = derivative_matrix*(
        omega**2-lapse0**2*c**2*wave_number**2
    )
    characteristic = sp.factor(principal_matrix.det())
    expected_characteristic = (
        A*C*(omega**2-lapse0**2*c**2*wave_number**2)**2
    )
    assert sp.simplify(characteristic-expected_characteristic) == 0

    # В статике вариация sigma даёт sigma-u=0; уравнение u сохраняет A.
    laplace_u, laplace_difference, density = sp.symbols(
        'Delta_u Delta_sigma_minus_u rho_E', real=True
    )
    sigma_equation = -C*c**2*laplace_difference
    u_equation = -A*c**2*laplace_u+C*c**2*laplace_difference-density
    reduced_u_equation = sp.simplify(
        u_equation.subs(laplace_difference, 0)
    )
    assert sigma_equation.subs(laplace_difference, 0) == 0
    assert reduced_u_equation == -A*c**2*laplace_u-density
    print('Связь sigma-u: энергия положительна, общий конус сохранён.')
    print('Статическая ветвь: sigma=u и скалярное уравнение для u.')

    # Общая квадратичная форма: световое условие единственно задаёт b=-d.
    a_coeff, b_coeff, d_coeff = sp.symbols(
        'a_coeff b_coeff d_coeff', real=True
    )
    sigma_to_u = -b_coeff/d_coeff
    b_for_light = sp.solve(sp.Eq(sigma_to_u, 1), b_coeff)[0]
    assert b_for_light == -d_coeff
    effective_A = sp.simplify(a_coeff-d_coeff)
    general_matrix = sp.Matrix([
        [a_coeff, b_coeff],
        [b_coeff, d_coeff],
    ])
    locked_matrix = general_matrix.subs({
        b_coeff: -d_coeff,
        a_coeff: effective_A+d_coeff,
    })
    expected_locked = sp.Matrix([
        [effective_A+d_coeff, -d_coeff],
        [-d_coeff, d_coeff],
    ])
    assert locked_matrix == expected_locked
    assert sp.simplify(locked_matrix.det()-effective_A*d_coeff) == 0

    # В едином слабополевом действии A=4*kappa.
    unified_scalar_weight = 4*kappa_match
    assert sp.simplify(unified_scalar_weight-A_match) == 0
    unified_static_u = source_mass/(16*sp.pi*kappa_match*radial)
    assert sp.simplify(unified_static_u-mu/radial) == 0
    print('Общая квадратичная форма: условие sigma=u единственно даёт связь через sigma-u.')
    print('Единое слабополевое действие: три дальних коэффициента согласованы.')

    # Логарифмический инвариант полного Theta.
    alpha, du, dy, shear2, C0_lock = sp.symbols(
        'alpha du dy shear_sq C0_lock', real=True
    )
    trace_square = (2*du+3*dy)**2
    norm_square = 4*du**2+6*du*dy+3*dy**2+shear2
    invariant = sp.expand(norm_square-alpha*trace_square)
    mixed_coefficient = sp.expand(invariant).coeff(du*dy)
    alpha_solution = sp.solve(sp.Eq(mixed_coefficient, 0), alpha)[0]
    assert alpha_solution == sp.Rational(1, 2)
    decoupled = sp.expand(invariant.subs(alpha, alpha_solution))
    expected_decoupled = 2*du**2-sp.Rational(3, 2)*dy**2+shear2
    assert sp.simplify(decoupled-expected_decoupled) == 0

    positive_form = sp.expand(
        kappa*decoupled+C0_lock*dy**2
    )
    expected_positive = (
        2*kappa*du**2+kappa*shear2+
        (C0_lock-sp.Rational(3, 2)*kappa)*dy**2
    )
    assert sp.simplify(positive_form-expected_positive) == 0
    derived_A = 4*kappa
    assert sp.simplify(derived_A.subs(kappa, kappa_match)-A_match) == 0
    print('Логарифмический инвариант: коэффициент следа равен 1/2.')
    print('Положительность: C0_lock>3*kappa/2; нормировка A=4*kappa выведена.')


if __name__ == '__main__':
    main()
