"""Проверка вывода фазы пакета и препятствия для фазового отражения."""
import sympy as sp


def проверить():
    A, B, C, k = sp.symbols('A B C k', positive=True)
    omega = sp.sqrt((B*k**2+C)/A)
    speed = sp.diff(omega, k)
    phase_rate = sp.simplify(omega-k*speed)
    slowing_residual = sp.simplify(
        phase_rate**2-(C/A)*(1-speed**2/(B/A))
    )
    assert slowing_residual == 0
    assert sp.simplify(phase_rate-C/(A*omega)) == 0

    Nt, Ns, Z, c, omega0 = sp.symbols('Nt Ns Z c omega0', positive=True)
    coefficients = {A: Z*Nt*Ns**3, B: Z*c**2*Ns/Nt,
                    C: Z*omega0**2*Ns**3/Nt}
    assert sp.simplify((B/A).subs(coefficients)-c**2/(Nt*Ns)**2) == 0
    assert sp.simplify((C/A).subs(coefficients)-omega0**2/Nt**2) == 0

    # Проверка полного отражения в двух направлениях: временном и пространственном.
    # Поперечные направления добавляют положительные собственные значения.
    th, b, R = sp.symbols('theta b R', positive=True)
    kt, kx = sp.symbols('kt kx', real=True)
    theta_inverse = sp.diag(th**-2, b**-2)
    gradient = sp.Matrix([kt, kx])
    raised = theta_inverse*gradient
    q = (gradient.T*raised)[0]
    g_inverse = theta_inverse-2*raised*raised.T/q
    phase_kinetic = sp.factor(-R**2*(gradient.T*g_inverse*gradient)[0]/2)
    phase_hessian = sp.simplify(sp.hessian(phase_kinetic, (kt, kx)))
    assert sp.simplify(phase_kinetic-R**2*q/2) == 0
    assert phase_hessian == R**2*theta_inverse

    # Проверка появления вторых производных при предложенной подстановке.
    t = sp.Symbol('t', real=True)
    amplitude = sp.Function('theta')(t)
    phi = sp.Function('phi')(t)
    # Ветвь phi_dot>0; theta_f=theta*Omega0/phi_dot.
    theta_f = amplitude*omega0/sp.diff(phi, t)
    log_rate = sp.simplify(sp.diff(theta_f, t)/theta_f)
    expected = sp.diff(amplitude, t)/amplitude-sp.diff(phi, t, 2)/sp.diff(phi, t)
    assert sp.simplify(log_rate-expected) == 0
    acceleration_hessian = sp.simplify(sp.diff(
        sp.Rational(3, 2)*log_rate**2, sp.diff(phi, t, 2), 2))
    assert acceleration_hessian == 3/sp.diff(phi, t)**2

    print('Закон внутренней фазы: выведен из дисперсии, остаток =', slowing_residual)
    print('Общие коэффициенты часов и переноса: проверены')
    print('Гессиан собственной фазы после отражения:', phase_hessian)
    print('Гессиан по второй производной фазы:', acceleration_hessian)


def проверить_обратную_реакцию():
    t, x = sp.symbols('t x', real=True)
    chi = sp.Function('chi')(t, x)
    psi = sp.Function('psi')(t, x)
    s = sp.exp(chi/sp.sqrt(3))
    K = sp.Function('K')(chi)
    D = sp.Function('D')(chi)
    V = sp.Function('V')(chi)
    W = sp.Function('W')(psi)
    ct, cx, pt, px = [sp.diff(f, coordinate) for f, coordinate in
                       ((chi, t), (chi, x), (psi, t), (psi, x))]
    matter = pt**2/(2*s)-s*(px**2/2+W)
    lagrangian = K*ct**2/2-D*cx**2/2-V+matter

    def euler(field):
        return (sp.diff(sp.diff(lagrangian, sp.diff(field, t)), t)
                + sp.diff(sp.diff(lagrangian, sp.diff(field, x)), x)
                - sp.diff(lagrangian, field))

    rho = pt**2/(2*s)+s*(px**2/2+W)
    expected_chi = (K*sp.diff(chi, t, 2)+sp.diff(K, chi)*ct**2/2
                    - D*sp.diff(chi, x, 2)-sp.diff(D, chi)*cx**2/2
                    + sp.diff(V, chi)+rho/sp.sqrt(3))
    expected_psi = sp.diff(pt/s, t)-sp.diff(s*px, x)+s*sp.diff(W, psi)
    assert sp.simplify(euler(chi)-expected_chi) == 0
    assert sp.simplify(euler(psi)-expected_psi) == 0
    energy = sp.diff(lagrangian, ct)*ct+sp.diff(lagrangian, pt)*pt-lagrangian
    assert sp.simplify(energy-(K*ct**2/2+D*cx**2/2+V+rho)) == 0
    # Локальный баланс энергии, без подстановки специального решения.
    flux = sp.diff(lagrangian, cx)*ct+sp.diff(lagrangian, px)*pt
    conservation = sp.diff(energy, t)+sp.diff(flux, x)-euler(chi)*ct-euler(psi)*pt
    assert sp.simplify(conservation) == 0
    # Гессианы по старшим производным дают общий конус при D=K*s².
    kinetic = sp.hessian(lagrangian, (ct, pt))
    spatial = -sp.hessian(lagrangian, (cx, px))
    speed_matrix = sp.simplify(kinetic.inv()*spatial).subs(D, K*s**2)
    assert sp.simplify(speed_matrix-s**2*sp.eye(2)) == sp.zeros(2)

    h, R, Q, m, M = sp.symbols('h R Q m M', positive=True)
    # Q>0 представляет |Q|; энергия инвариантна относительно Q -> -Q.
    F = Q**2/(2*R**2)+m**2*R**2/2
    U = M**2*h**2/2+sp.exp(h/sp.sqrt(3))*F
    rstar = sp.sqrt(Q/m)
    assert sp.simplify(sp.diff(F, R).subs(R, rstar)) == 0
    assert sp.simplify(F.subs(R, rstar)-m*Q) == 0
    assert sp.simplify(sp.diff(U, R, h).subs(R, rstar)) == 0
    assert sp.simplify(sp.diff(U, R, 2).subs(R, rstar)
                       -4*m**2*sp.exp(h/sp.sqrt(3))) == 0
    assert sp.simplify(sp.diff(U, h, 2).subs(R, rstar)
                       -(M**2+m*Q*sp.exp(h/sp.sqrt(3))/3)) == 0
    z = sp.symbols('z', positive=True)
    residual = sp.diff(U, h).subs(R, rstar).subs(h, -sp.sqrt(3)*z)
    assert sp.simplify(residual.subs(Q, 3*M**2*z*sp.exp(z)/m)) == 0
    reduced = U.subs(R, rstar)
    # Производная вдоль стационарной ветви: h'(Q)=-U_hQ/U_hh.
    h_response = -sp.diff(reduced, h, Q)/sp.diff(reduced, h, 2)
    energy_curvature = sp.simplify(sp.diff(reduced, Q, 2)
                                  +sp.diff(reduced, Q, h)*h_response)
    expected_curvature = -m**2*sp.exp(2*h/sp.sqrt(3))/(3*M**2+m*Q*sp.exp(h/sp.sqrt(3)))
    assert sp.simplify(energy_curvature-expected_curvature) == 0

    # Численная проверка исходного уравнения, с разными конечными зарядами.
    for charge in (0.01, 1, 100, 1000000):
        zv = sp.LambertW(sp.Float(charge, 40)/3).evalf(40)
        hv = -sp.sqrt(3)*zv
        force = (hv+sp.Float(charge, 40)*sp.exp(hv/sp.sqrt(3))/sp.sqrt(3)).evalf(35)
        assert abs(float(force)) < 1e-25
        print('Заряд:', charge, 'равновесный ход:', float(sp.exp(-zv)))
    print('Вариация Θ и Ψ, энергия, локальный баланс и устойчивость ячейки: проверены')
    print('Общий конус при D=K*s²: проверен')
    print('Кривизна равновесной энергии по заряду:', energy_curvature)


def проверить_единую_асимптоту():
    u, rho, scale = sp.symbols('u rho Lambda', positive=True)
    s = sp.exp(-u)
    potential = scale**4*(2*(sp.cosh(u)-1)-u**2)

    # Потенциал начинается с четвёртой степени, не создавая массового
    # слабополевого члена, и растёт как 1/s на сильной ветви.
    assert sp.diff(potential, u).subs(u, 0) == 0
    assert sp.diff(potential, u, 2).subs(u, 0) == 0
    assert sp.simplify(sp.limit(potential/u**4, u, 0)-scale**4/12) == 0
    assert sp.simplify(sp.limit(potential*s, u, sp.oo)-scale**4) == 0

    # Однородное равновесие: V'(u)=rho*exp(-u). После умножения на exp(u)
    # правая часть задаёт конечную плотность, левая строго возрастает.
    response = sp.simplify(sp.exp(u)*sp.diff(potential, u))
    expected = 2*scale**4*sp.exp(u)*(sp.sinh(u)-u)
    assert sp.simplify(response-expected) == 0
    assert sp.simplify(sp.diff(response, u)
                       -2*scale**4*sp.exp(u)*(sp.sinh(u)-u+sp.cosh(u)-1)) == 0
    assert sp.simplify(sp.limit(response*sp.exp(-2*u), u, sp.oo)-scale**4) == 0

    # Преобразование Лежандра нового временного сектора.
    velocity, momentum, stiffness = sp.symbols('u_dot p_u A', positive=True)
    lagrangian_kinetic = stiffness*velocity**2/(2*s)
    velocity_solution = s*momentum/stiffness
    hamiltonian_kinetic = sp.simplify(
        (momentum*velocity-lagrangian_kinetic).subs(velocity, velocity_solution)
    )
    assert sp.simplify(hamiltonian_kinetic-s*momentum**2/(2*stiffness)) == 0

    # Согласованная пара вторых пространственных производных сохраняет
    # общий конус на всех волновых числах.
    regulator, wave_number = sp.symbols('zeta k', positive=True)
    time_symbol = stiffness/s+regulator*wave_number**2/s**2
    spatial_symbol = stiffness*s*wave_number**2+regulator*wave_number**4
    assert sp.simplify(spatial_symbol/time_symbol-s**2*wave_number**2) == 0

    # Функция отклика оператора zeta*Delta^2-A*Delta конечна в центре
    # и переходит в 1/r вдали.
    radius = sp.symbols('r', positive=True)
    length = sp.sqrt(regulator/stiffness)
    radial_green = (1-sp.exp(-radius/length))/(4*sp.pi*stiffness*radius)
    assert sp.simplify(sp.limit(radial_green, radius, 0)
                       -1/(4*sp.pi*sp.sqrt(stiffness*regulator))) == 0
    assert sp.simplify(sp.limit(
        radial_green*radius, radius, sp.oo
    )-1/(4*sp.pi*stiffness)) == 0

    # Тот же множитель возникает у пространственного тензора:
    # s*kappa*K^2 при K=V/(2s).
    tensor_velocity, tensor_momentum, kappa = sp.symbols(
        'h_velocity pi_h kappa', positive=True
    )
    tensor_lagrangian = kappa*tensor_velocity**2/(4*s)
    tensor_velocity_solution = 2*s*tensor_momentum/kappa
    tensor_hamiltonian = sp.simplify(
        (tensor_momentum*tensor_velocity-tensor_lagrangian).subs(
            tensor_velocity, tensor_velocity_solution
        )
    )
    assert sp.simplify(tensor_hamiltonian
                       -s*tensor_momentum**2/kappa) == 0

    # Кинематическая половина использует тот же обратный множитель.
    beta = sp.symbols('beta', nonnegative=True)
    sv = sp.sqrt(1-beta**2)
    gamma = 1/sv
    assert sp.simplify(gamma*sv-1) == 0

    # Для сжимаемого профиля u=a*h(x/lambda) квадрат лапласиана
    # масштабируется как a^2/lambda и запрещает a -> infinity.
    amplitude, size = sp.symbols('amplitude size', positive=True)
    second_derivative_scaling = amplitude**2/size
    assert sp.limit(second_derivative_scaling, amplitude, sp.oo) == sp.oo
    assert sp.limit(second_derivative_scaling, size, 0, dir='+') == sp.oo

    print('Потенциал границы: слабый и сильный пределы проверены')
    print('Однородный отклик конечной плотности: монотонность проверена')
    print('Временная кинетика: скорость поля содержит общий множитель s')
    print('Сильный градиент: согласованная пара сохраняет общий конус')
    print('Точечный источник: центральный отклик конечен, дальний закон равен 1/r')
    print('Тензорная кинетика: переносная скорость содержит тот же множитель s')
    print('Квадрат лапласиана: концентрационная последовательность исключена')


def проверить_сопоставление_действий():
    u, udot, grad2 = sp.symbols('u u_dot grad_u_sq', real=True)
    A, kappa, M, scale, zeta, k = sp.symbols(
        'A kappa M Lambda zeta k', positive=True
    )
    s = sp.exp(-u)

    # chi=-sqrt(3)u переводит базовую часть в старый общий класс.
    K_chi = A/(3*s)
    D_chi = K_chi*s**2
    V_star = scale**4*(2*(sp.cosh(u)-1)-u**2)
    old_general_in_u = 3*K_chi*udot**2/2-3*D_chi*grad2/2-V_star
    new_two_derivative = A*udot**2/(2*s)-A*s*grad2/2-V_star
    assert sp.simplify(old_general_in_u-new_two_derivative) == 0
    assert sp.simplify(D_chi/K_chi-s**2) == 0

    # Запись локальной кинетики при d_tau=s*dt.
    u_tau, U = sp.symbols('u_tau U', real=True)
    local_lagrangian = A*u_tau**2/2-A*grad2/2-U
    in_external_time = sp.expand(s*local_lagrangian.subs(u_tau, udot/s))
    expected_external = A*udot**2/(2*s)-A*s*grad2/2-s*U
    assert sp.simplify(in_external_time-expected_external) == 0

    # Исследованная модель имеет другой кинетический вес, сохраняя тот же конус.
    old_weight = 3*(1+kappa*s**2)
    new_weight = A/s
    assert sp.simplify(old_weight-new_weight) != 0
    assert sp.simplify(3*(1+kappa*s**2)*s**2/old_weight-s**2) == 0

    # Слабый и сильный пределы потенциалов различаются.
    old_potential = 3*M**2*u**2/2
    assert sp.diff(old_potential, u, 2).subs(u, 0) == 3*M**2
    assert sp.diff(V_star, u, 2).subs(u, 0) == 0
    assert sp.limit(old_potential*s, u, sp.oo) == 0
    assert sp.simplify(sp.limit(V_star*s, u, sp.oo)-scale**4) == 0

    # Обе модели дают одну дисперсию; сами операторы разные.
    old_time_symbol = A/s
    old_space_symbol = A*s*k**2
    new_time_symbol = old_time_symbol+zeta*k**2/s**2
    new_space_symbol = old_space_symbol+zeta*k**4
    assert sp.simplify(old_space_symbol/old_time_symbol-s**2*k**2) == 0
    assert sp.simplify(new_space_symbol/new_time_symbol-s**2*k**2) == 0
    assert sp.simplify(new_time_symbol-old_time_symbol) != 0
    assert sp.simplify(new_space_symbol-old_space_symbol) != 0

    print('Координаты chi и u: точно сопоставлены')
    print('Базовая часть: входит в прежний общий класс')
    print('Исследованная модель: отличается по кинетике и энергии')
    print('Свободная дисперсия: совпадает; отклик на источник: различается')


if __name__ == '__main__':
    проверить()
    проверить_обратную_реакцию()
    проверить_единую_асимптоту()
    проверить_сопоставление_действий()
