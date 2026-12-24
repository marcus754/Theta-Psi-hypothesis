"""Счёт по наклонам фаз. Пространственные компоненты выражены в единицах X/c."""

import sympy as sp


def opposite(right, left):
    return (right+left)/sp.Integer(2), (left-right)/sp.Integer(2)


def tetrahedron():
    return sp.Matrix([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])/sp.sqrt(3)


def reconstruct(directions, slopes):
    """Восстановление по минимальному числу направлений."""
    matrix = sp.ones(directions.rows, 1).row_join(-directions)
    if matrix.rows != matrix.cols or matrix.rank() != matrix.cols:
        raise ValueError("Нужен полный набор независимых фазовых измерений.")
    return (matrix.inv()*sp.Matrix(slopes)).applyfunc(sp.simplify)


def phase_extensions():
    energy, momentum, mass, c = sp.symbols("E p m c", positive=True)
    duration, distance, weight = sp.symbols("T X lambda", real=True)
    constraint = energy**2-c**2*momentum**2-mass**2*c**4
    first = energy*duration-momentum*distance
    second = first+weight*constraint**2
    shell = sp.sqrt(c**2*momentum**2+mass**2*c**4)
    return (energy, momentum), shell, constraint, first, second, weight


def relative_speed(right, left):
    duration, displacement = opposite(right, left)
    return sp.cancel(displacement/duration)


def change_observer(right, left, speed, common=1):
    ratio = sp.sqrt((1+speed)/(1-speed))
    return common*ratio*right, common*left/ratio


def clock(segments):
    return sum(sp.sqrt(right*left) for right, left in segments)


def free_action():
    t, x, c, scale = sp.symbols("T X c K", positive=True)
    action = -scale*sp.sqrt(t**2-x**2/c**2)
    energy = -action.diff(t)
    momentum = action.diff(x)
    return t, x, c, scale, energy, momentum


def invariant_terms(order):
    """Производные неизменного веса при взаимно обратных масштабах."""
    return [(i, j) for i in range(order+1) for j in range(order+1-i) if i-j == 0]


def stationary_wave(u, v, coupling):
    """Стационарная спектральная составляющая в положительной ветви."""
    alpha = sp.Symbol("alpha", positive=True)
    phase = alpha*u+coupling*v/alpha
    root, = sp.solve(phase.diff(alpha), alpha)
    return root, sp.simplify(coupling/root), sp.simplify(phase.subs(alpha, root))


def packet_velocity(alpha, coupling, c):
    """Производная частоты по волновому числу вдоль спектральной ветви."""
    frequency = alpha+coupling/alpha
    wave_number = (alpha-coupling/alpha)/c
    return sp.factor(frequency.diff(alpha)/wave_number.diff(alpha))


def coupled_directions():
    """Гамильтониан двух направлений, фаза связи убрана выбором базиса."""
    p, c, g, hbar = sp.symbols("p c g hbar", positive=True)
    matrix = sp.Matrix([[c*p, hbar*g], [hbar*g, -c*p]])
    return p, c, g, hbar, matrix


def force_trial(g, force, cycles=4, c=1., hbar=1., tolerance=1e-12):
    """Ускорение из амплитуд в слабом однородном поле."""
    from math import pi, sqrt
    from scipy.integrate import solve_ivp

    def evolution(time, state):
        right, left = state
        diagonal = c*force*time/hbar
        return [-1j*(diagonal*right+g*left), -1j*(g*right-diagonal*left)]

    duration = cycles*pi/g
    initial = [complex(1/sqrt(2))]*2
    solution = solve_ivp(evolution, (0, duration), initial, method="DOP853",
                         rtol=tolerance, atol=tolerance/10)
    if not solution.success:
        raise ArithmeticError(solution.message)
    right, left = abs(solution.y[:, -1])**2
    speed = c*(right-left)/(right+left)
    return force*duration/speed, abs(right+left-1)


def clock_response(rate, length):
    """Матрица из двух граничных условий для часов и фронта."""
    basis = sp.Matrix([[1, -1], [1, 1]])
    return basis*sp.diag(rate, length)*basis.inv()


def weak_angle():
    """Безразмерный угол в первом порядке при b=1."""
    b, z, u = sp.symbols("b z u", positive=True)
    weight = sp.Symbol("zeta", real=True)
    potential = u/sp.sqrt(z**2+b**2)
    index = (1+weight*potential)/(1-potential)
    gradient = sp.diff(sp.log(index), b, u).subs({u: 0, b: 1})
    return weight, sp.simplify(-2*sp.integrate(gradient, (z, 0, sp.oo)))


def ray_angle(weight, strength, limit=10000.):
    """Прямое интегрирование луча для пробного n=(1+ζu)/(1-u), b=1."""
    return trajectory_angle(lambda u: (1+weight)/((1-u)*(1+weight*u)), strength, limit)


def trajectory_angle(log_slope, strength, limit=10000.):
    """Угол траектории по производной логарифма импульса при постоянной энергии."""
    from math import hypot, tan
    from scipy.integrate import solve_ivp

    def rhs(z, state):
        x, angle = state
        distance = hypot(x, z)
        u = strength/distance
        slope = tan(angle)
        derivative = log_slope(u)
        return slope, -derivative*u*(x-z*slope)/distance**2

    result = solve_ivp(rhs, (-limit, limit), [1., 0.], method="DOP853",
                       rtol=1e-11, atol=1e-16)
    if not result.success:
        raise ArithmeticError(result.message)
    return -result.y[1, -1]


def weak_packet():
    """Инерция, падение и источник из одной матрицы при фиксированном импульсе."""
    u, p, xi = sp.symbols("u p xi", real=True)
    c, gap = sp.symbols("c C0", positive=True)
    rate, length = 1-u, 1+u
    local = gap*(1+xi*u)
    matrix = sp.Matrix([[c*p/length, local], [local, -c*p/length]])*rate
    energy = sp.sqrt((matrix*matrix)[0, 0])
    inverse = energy.diff(p, 2).subs({p: 0, u: 0})
    source = -energy.diff(u).subs(u, 0)
    return (u, p, xi, c, gap), matrix, energy, sp.simplify(1/inverse), source


def fall_trial(gap, xi=0., strength=1e-5, duration=1.):
    """Гамильтоновы траектории при c=1, u=сила*X и старте из покоя."""
    from math import hypot
    from scipy.integrate import solve_ivp

    def derivatives(t, state):
        position, p = state
        u = strength*position
        s, length = 1-u, 1+u
        local = gap*(1+xi*u)
        energy = hypot(local, p/length)
        velocity = s*p/(energy*length**2)
        force = strength*(energy-s*(local*gap*xi-p**2/length**3)/energy)
        return velocity, force

    result = solve_ivp(derivatives, (0, duration), [0., 0.],
                       method="DOP853", atol=1e-15, rtol=1e-12)
    if not result.success:
        raise ArithmeticError(result.message)
    position, p = result.y[:, -1]
    u = strength*position
    energy = (1-u)*hypot(gap*(1+xi*u), p/(1+u))
    return 2*position/(strength*duration**2), p/(strength*duration), energy/gap


if __name__ == "__main__":
    for coupling in (0.5, 1., 2.):
        for strength in (1e-4, 1e-5, 1e-6):
            print("Связь", coupling, "сила", strength,
                  "масса и ошибка нормы", *force_trial(coupling, strength))


def packet_angle(beta, strength, propagation):
    """Отклонение при переменной энергии покоя с откликом распространения или без."""
    if not 0 < beta <= 1:
        raise ValueError("Скорость должна быть положительна и не превышать c")

    def log_slope(u):
        a = 1-u
        mass = (1-beta**2)*a/(1-(1-beta**2)*a*a)
        return mass + (2/(1-u*u) if propagation else 0)

    return trajectory_angle(log_slope, strength)


def stress_response():
    """Линейное отклонение внутри сферы, нормированное на нуль снаружи."""
    r, radius, p0, gamma = sp.symbols("r R p0 gamma", positive=True)
    radial = p0*(1-r**2/radius**2)**3
    tangent = radial + r*radial.diff(r)/2
    trace = radial + 2*tangent
    slope = -gamma*sp.integrate(r**2*trace, (r, 0, r))/r**2
    deviation = -sp.integrate(slope, (r, r, radius))
    return (r, radius, p0, gamma), radial, tangent, sp.factor(deviation)
