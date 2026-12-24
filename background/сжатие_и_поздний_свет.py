"""Тонкая оболочка при H=M. Единицы c=H=R_*=1."""
from math import sqrt

from scipy.integrate import quad
from scipy.optimize import brentq
import sympy as sp

from восстановление_отклика_тетта import b as field


def barrier(radius):
    return radius**2*(2*radius-1)/(radius-1)**2


critical_radius = (3+sqrt(5))/2
critical_j = sqrt(barrier(critical_radius))


def scalar_beta2(radius, j=0):
    return 1-(1-1/radius)**2*(1+(j/radius)**2)


def scalar_distance(radius):
    u = sqrt(2*radius-1)
    return (u**3+3*u-4)/6


def scalar_time(radius, start):
    return quad(lambda x: 1/((1-1/x)**2*sqrt(scalar_beta2(x))),
                radius, start, epsrel=1e-11)[0]


def scalar_turn(j):
    if j < critical_j:
        return None
    if j == critical_j:
        return critical_radius
    return brentq(lambda x: barrier(x)-j*j, critical_radius, j*j)


def profile(factor):
    """F и её логарифмическая производная для обеих связей."""
    return (sp.lambdify(field, factor, "math"),
            sp.lambdify(field, -factor.diff(field)/(2*factor), "math"))


profiles = {"А": profile((1-field)**2), "Б": profile((1+field)**-2)}


def layer(b, variant):
    """Находим положительный корень на ветви падения."""
    if not 0 <= b < 1:
        raise ValueError("Вне ветви падения.")
    if b == 0:
        return float("inf"), 1, 0, 0, 1
    factor, slope = profiles[variant]

    def root(q):
        return (1-b)/(1+b*q*slope(b))

    def residual(q):
        d = root(q)
        return q-1+(d*(2-b-d))**2

    q = brentq(residual, 0, 1, xtol=1e-15)
    d = root(q)
    radius = 1/(b*(2-b-d))
    momentum = -sqrt(q)*b*radius/(d*factor(b))
    return radius, d, q, momentum, d*d*factor(b)


def corrected_state(radius):
    """Стационарные связи исправленной оболочки при H=M=1."""
    if radius <= 1:
        raise ValueError("Требуется X>1.")
    h = 1/radius
    deficit = (radius-1)/radius

    def residual(m):
        scale = 1+m+1.5*m*m
        ratio = 1-(2+0.75*m)*m**3/h
        return m*(1+m)*scale*ratio/h-(ratio-deficit)*(ratio+deficit)

    # При m=0,4 левая часть больше 1, а при m³=h²/2 правая отрицательна.
    upper = min(0.4, (h*h/2)**(1/3))
    m = brentq(residual, 0, upper, xtol=1e-28)
    scale = 1+m+1.5*m*m
    d = deficit/scale
    spatial = d*(1+m)
    k = (h-(2+0.75*m)*m**3)/scale
    q = m*(1+m)/k
    momentum = -sqrt(q)*k*radius/(d*spatial**2)
    return 1-spatial, (radius, d, q, momentum, d*d*spatial**2)


def at_radius(radius, variant):
    if variant == "А+":
        return corrected_state(radius)
    if not 1 < radius:
        raise ValueError("Радиус должен превышать единицу.")
    b = brentq(lambda t: layer(t, variant)[0]-radius, 0, 1-1e-10, xtol=1e-15)
    return b, layer(b, variant)


def travel(variant, start=1.04, end=1.0, time=False):
    """При time=False интегрируем путь света, иначе время сжатия."""
    if time and end <= 1:
        raise ValueError("До предельного радиуса время бесконечно.")

    def integrand(radius):
        _, (_, _, q, _, light) = at_radius(radius, variant)
        return 1/(sqrt(q)*(light if time else 1))

    return quad(integrand, end, start, epsrel=1e-9, epsabs=1e-12)[0]


def last_emission(variant):
    return brentq(lambda start: travel(variant, start=start)-1, 1.01, 3)


def shell_state(x, name):
    """Скорость падения в долях c, ход часов, скорость луча в опорных метках, b."""
    if name == "С":
        s = (1-1/x)**2
        return sqrt(scalar_beta2(x)), s, s, 0
    b, (_, d, q, _, light) = at_radius(x, name)
    return sqrt(q), d*d, light, b


def outside(x, z, name, state):
    """Ход, характеристика и её пространственная производная вне оболочки."""
    if name == "С":
        return (1-1/z)**2, (1-1/z)**2, 2*(1-1/z)/z**2
    if name == "А+":
        root = sqrt(state[1])
        d = 1-(1-root)*x/z
        zeta = (1-root-state[3])*x/(z*sqrt(root))
        spatial = d+sqrt(d)*zeta
        derivative = (1-d)/z
        gradient = derivative*(1+zeta/(2*sqrt(d)))-sqrt(d)*zeta/z
        speed = (d*spatial)**2
        return d*d, speed, 2*speed*(derivative/d+gradient/spatial)
    factor, slope = profiles[name]
    a = (1-sqrt(state[1]))*x/z
    b = state[3]*x/z
    rate = (1-a)**2
    speed = rate*factor(b)
    return rate, speed, 2*speed*(a/(1-a)+b*slope(b))/z


def optical_interval(start, end, name):
    def integrand(x):
        return 1/(x*shell_state(x, name)[0])
    return quad(integrand, end, start, epsabs=1e-12)[0]


def event_trajectory(start, name, receiver=5, tol=2e-11):
    """Решение уравнений местного отношения и перенос фазы до приёмника."""
    from math import exp, log
    from scipy.integrate import solve_ivp

    def local(_, state):
        y, log_x = state
        beta = shell_state(exp(log_x), name)[0]
        return [1+beta*y, -beta]

    def crossing(_, state):
        return state[0]-1

    crossing.terminal = True
    end = optical_interval(start, 1, name)
    # У самой границы переходим к интегралу по X, без вычисления поля в X=1.
    if end < log(2):
        return None
    if name == "С":
        reach = scalar_distance(start)
    else:
        reach = travel(name, start=start)
    if reach <= 1:
        return None
    # X в момент встречи не ниже 1+(reach-1)/(1+1/beta(start)).
    lower = 1+0.5*(reach-1)/(1+1/shell_state(start, name)[0])
    finish = optical_interval(start, lower, name)
    sol = solve_ivp(local, (0, finish), [0, log(start)], method="DOP853",
                    events=crossing, rtol=tol, atol=tol/10, max_step=finish/40)
    if not sol.t_events[0].size:
        raise ArithmeticError("Не удалось найти пересечение.")
    hit = exp(sol.y_events[0][0][1])

    def exterior(x, state):
        z, _ = state
        shell = shell_state(x, name)
        _, speed, gradient = outside(x, z, name, shell)
        fall = shell[0]*shell[2]
        return [-speed/fall, gradient/fall]

    def arrival(_, state):
        return state[0]-receiver

    arrival.terminal = True
    sol = solve_ivp(exterior, (hit, 1+1e-8), [hit, 0], events=arrival,
                    method="DOP853", rtol=tol, atol=tol/10, max_step=(hit-1)/24)
    if not sol.t_events[0].size:
        raise ArithmeticError("Не удалось найти приём.")
    detected = sol.t_events[0][0]
    k = exp(sol.y_events[0][0][1])
    rate, speed, _ = outside(detected, receiver, name, shell_state(detected, name))
    _, s, light, _ = shell_state(start, name)
    return hit, detected, k*speed*s/(rate*light)


def paired_phases(start, name, step=1e-4, receiver=5):
    """Раздельная интеграция соседних фронтов в опорной радиальной метке."""
    from scipy.integrate import solve_ivp

    def path(start_x):
        def ray(x, state):
            z = state[0]
            shell = shell_state(x, name)
            speed = shell[2] if z <= x else outside(x, z, name, shell)[1]
            return [-speed/(shell[0]*shell[2])]

        def hit_receiver(_, state):
            return state[0]-receiver

        hit_receiver.terminal = True
        result = solve_ivp(ray, (start_x, 1+1e-8), [0], events=hit_receiver,
                           method="DOP853", rtol=2e-13, atol=1e-14, max_step=0.025)
        if not result.t_events[0].size:
            raise ArithmeticError("Соседний фронт не достиг приёмника.")
        return result.t_events[0][0]

    def clock(x, center):
        shell = shell_state(x, name)
        rate = shell[1] if center else outside(x, receiver, name, shell)[0]
        return rate/(shell[0]*shell[2])

    emitted = quad(clock, start-step, start+step, args=(True,))[0]
    received = quad(clock, path(start-step), path(start+step), args=(False,))[0]
    return emitted/received


if __name__ == "__main__":
    print("Пороговый момент", critical_j, "поворот при j=4", scalar_turn(4))
    print("Последний предельный запуск", brentq(lambda x: scalar_distance(x)-1, 1, 3))
    print("Радиальный путь при испускании с X=1,1", scalar_distance(1.1))
    for variant in profiles:
        print("Предельный запуск", last_emission(variant))
        print(variant, "путь из центра при X=1,04", travel(variant))
        for end in (1.01, 1.001, 1.0001):
            print("До", end, "время", travel(variant, end=end, time=True))
