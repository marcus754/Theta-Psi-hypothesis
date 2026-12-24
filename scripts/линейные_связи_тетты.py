"""Проверка явно выбранной линейной ветви со связями; не новое полное ядро."""
import sympy as sp


def operator_data():
    eta = sp.diag(-1, 1, 1, 1)
    entries = sp.symbols('h0:10', real=True)
    h = sp.zeros(4)
    count = 0
    for i in range(4):
        for j in range(i, 4):
            h[i, j] = h[j, i] = entries[count]
            count += 1
    k = sp.Matrix(sp.symbols('k0:4', real=True))
    raised_k = eta*k
    square = k.dot(raised_k)
    trace = sp.trace(eta*h)
    divergence = h*raised_k
    double_divergence = raised_k.dot(divergence)
    a, b, c, d, e = sp.symbols('a b c d e', real=True)
    general = (a*square*h+b*(k*divergence.T+divergence*k.T)
               +c*(k*k.T)*trace+d*eta*double_divergence+e*eta*square*trace)
    solution = sp.solve([a+b, b+d, c+e, c-d], [b, c, d, e], dict=True)[0]
    operator = general.subs(solution).subs(a, 1)
    independent = sp.Matrix([operator[i, j] for i in range(4) for j in range(i, 4)])
    xi = sp.Matrix(sp.symbols('xi0:4', real=True))
    gauge = k*xi.T+xi*k.T
    gauge_values = [gauge[i, j] for i in range(4) for j in range(i, 4)]
    return dict(eta=eta, h=h, k=k, raised_k=raised_k, entries=entries,
                operator=operator, matrix=independent.jacobian(entries),
                solution=solution, coefficients=(a, b, c, d, e),
                gauge_values=gauge_values, xi=xi)


def homogeneous_kinetic():
    """Временная часть действия Фирца — Паули до решения связей.

    v_ab — производные h_ab по часам однородного опорного состояния.
    Общий положительный множитель M²/8 опущен.
    """
    signs = (-1, 1, 1, 1)
    entries = sp.symbols('v0:10', real=True)
    velocity = sp.zeros(4)
    index = 0
    for a in range(4):
        for b in range(a, 4):
            velocity[a, b] = velocity[b, a] = entries[index]
            index += 1
    trace = sum(signs[a]*velocity[a, a] for a in range(4))
    divergence = [-signs[b]*velocity[0, b] for b in range(4)]
    first = sum(signs[a]*signs[b]*velocity[a, b]**2
                for a in range(4) for b in range(4))
    second = 2*sum(signs[b]*divergence[b]**2 for b in range(4))
    third = -2*divergence[0]*trace
    fourth = -trace**2
    kinetic = sp.expand(first+second+third+fourth)
    return dict(velocity=velocity, entries=entries, kinetic=kinetic,
                hessian=sp.hessian(kinetic, entries))


def source_mapping():
    u, trace_x, rho, lagrangian = sp.symbols('u trace_X rho L_psi', real=True)
    flow_coupling, stress_coupling = sp.symbols('wF_over_c X_contract_T', real=True)
    original = u*rho+flow_coupling-stress_coupling+trace_x*lagrangian
    required = u*rho+flow_coupling-stress_coupling
    return dict(original=original, required=required, correction=-trace_x*lagrangian)


def static_probe():
    """Единая связь hT/2 на слабом статическом решении X=-uI,w=0.

Одна действительная компонента Ψ; у второй те же коэффициенты.
mu — частота покоя, k — волновое число. Сохраняется только порядок u.
"""
    u, velocity, gradient2 = sp.symbols('u psi_t gradient_squared', real=True)
    c, mu, k = sp.symbols('c mu k', positive=True)
    psi = sp.Symbol('psi', real=True)
    potential = mu*mu*psi*psi/2
    flat = velocity**2/2-c*c*gradient2/2-potential
    density = velocity**2/2+c*c*gradient2/2+potential
    stress_trace = c*c*gradient2+3*flat
    lagrangian = sp.expand(flat+u*(density+stress_trace))
    time_coefficient = sp.diff(lagrangian, velocity, 2)
    spatial_coefficient = -2*sp.diff(lagrangian, gradient2)/c**2
    mass_coefficient = -sp.diff(lagrangian, psi, 2)/mu**2
    omega = sp.sqrt((c*c*spatial_coefficient*k*k+mass_coefficient*mu*mu)
                    /time_coefficient)
    omega0 = sp.sqrt(mu*mu+c*c*k*k)
    correction = sp.simplify(sp.diff(omega, u).subs(u, 0))
    return dict(u=u, c=c, mu=mu, k=k, psi=psi, potential=potential,
                lagrangian=lagrangian, time_coefficient=time_coefficient,
                spatial_coefficient=spatial_coefficient, mass_coefficient=mass_coefficient,
                omega0=omega0, correction=correction)


def matter_completion():
    """Проверка одной стандартной ветви продолжения нормировки материи.

Матрица Q — вспомогательная запись коэффициентов; её полевое действие
не задаётся. D диагональна в ортонормированном собственном базисе.
"""
    s = sp.Symbol('s', positive=True)
    d = sp.symbols('d0:3', positive=True)
    D = sp.diag(*d)
    w = sp.Matrix(sp.symbols('w0:3', real=True))
    chi = (w.T*D.inv()*w)[0]
    Q_inverse = sp.BlockMatrix([[sp.Matrix([[-1/s**2]]), w.T/s],
                               [w/s, D]]).as_explicit()
    normalization = 1/sp.sqrt(D.det()*(1+chi))
    return dict(s=s, D=D, w=w, chi=chi, Q_inverse=Q_inverse,
                normalization=normalization, volume=s*normalization)


def clock_energy_comparison():
    """Две разные операции над пробным Ψ; стоимость источника не назначается.

Точная дисперсия взята как проверяемая кинематическая форма материи,
не как уже доказанное нелинейное продолжение кинетики Θ.
"""
    s, c, d, mu, k = sp.symbols('s c d mu k', positive=True)
    omega = s*sp.sqrt(mu*mu+c*c*d*k*k)
    velocity = sp.diff(omega, k)
    phase_rate = sp.simplify(omega-k*velocity)
    relative_rate = sp.simplify(phase_rate/(s*mu))
    return dict(s=s, c=c, d=d, mu=mu, k=k, omega=omega,
                velocity=velocity, phase_rate=phase_rate, relative_rate=relative_rate)


if __name__ == '__main__':
    e = operator_data()
    print('Коэффициенты самосопряжённого оператора с нулевой дивергенцией:', e['solution'])
    for vector in ([2, 0, 0, 1], [1, 0, 0, 1]):
        matrix = e['matrix'].subs(dict(zip(e['k'], vector)))
        print('Опорный ковектор:', vector, 'ранг:', matrix.rank())
    print('Линейная поправка к связи Ψ:', source_mapping()['correction'])
