"""Проверка связи встречных направлений и безмассовой радиальной ветви."""

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from background.скалярная_ветвь_с_полной_массой import stationary_rhs


def opposite_contractions():
    """Неортогональный базис для двух противоположных лучей."""
    a, b, u, w = sp.symbols("a b u w", positive=True)
    shift = sp.Symbol("shift", real=True)
    change = sp.Matrix([[a, shift], [0, b]])
    theta = change.T*change
    axis = change.T*sp.Matrix([1, 0])
    causal = theta-2*axis*axis.T
    right = u*change.inv()*sp.Matrix([1, 1])
    left = w*change.inv()*sp.Matrix([1, -1])
    return tuple(sp.simplify(x) for x in (
        right.dot(causal*right), left.dot(causal*left),
        right.dot(theta*left), right.dot(causal*left)/(u*w)))


def radial_sample(amplitude=0.1, omega=1., radii=(50., 100., 200., 400.), tol=1e-10):
    """Начальная задача в центральной нормировке v(0)=1, без стенки на конце."""
    if omega <= 0 or amplitude <= 0:
        raise ValueError("Требуется ненулевая волна положительной частоты.")
    start = 1e-6
    radius = np.asarray(radii, dtype=float)
    initial = [amplitude, 0., 1., 0.]
    curvature = stationary_rhs(0, initial, [omega], mass_frequency=0.)[[1, 3]]/3
    initial = np.array(initial)
    initial[[0, 2]] += curvature*start**2/2
    initial[[1, 3]] += curvature*start

    def rhs(r, state):
        values = stationary_rhs(r, state[:4], [omega], mass_frequency=0.)
        phi, slope, v, dv = state[:4]
        values[[1, 3]] -= 2*state[[1, 3]]/r
        energy = 2*np.pi*r**2*((omega*phi/v)**2+(v*slope)**2)
        return [*values, energy]

    sol = solve_ivp(rhs, (start, radius[-1]), [*initial, 0.], t_eval=radius,
                    rtol=tol, atol=tol*1e-4, method="DOP853")
    if not sol.success:
        raise ArithmeticError(sol.message)
    phi, slope, v, dv, energy = sol.y
    intensity = (v**2*(phi+radius*slope))**2+(omega*radius*phi)**2
    return radius, v, intensity, energy


def mixing_source():
    """Стационарная связь с действительной компонентой Θ."""
    hbar, scale, coefficient, eps = sp.symbols("hbar B lambda epsilon", positive=True)
    component, coherence = sp.symbols("chi C", real=True)
    energy = scale*component**2/2+2*hbar*coefficient*component*eps**2*coherence
    root, = sp.solve(energy.diff(component), component)
    return coefficient*root, eps, coherence


def vacuum_branches():
    """Общая постоянная эрмитова добавка к двум направлениям."""
    c, hbar, g = sp.symbols("c hbar g", positive=True)
    k, shift, offset, phase = sp.symbols("k Z U phi", real=True)
    matrix = sp.Matrix([[offset+c*k+shift, g*sp.exp(sp.I*phase)],
                        [g*sp.exp(-sp.I*phase), offset-c*k-shift]])
    return (c, hbar, g, k, shift, offset), matrix


def auxiliary_vacuum():
    """Стационарная связь фона и плотности в пробном действии."""
    b, coupling, background, n = sp.symbols("B lambda chi0 n", positive=True)
    chi = sp.Symbol("chi", real=True)
    energy = b*(chi-background)**2/2+n*coupling**2*chi**2
    root, = sp.solve(energy.diff(chi), chi)
    effective = sp.factor(energy.subs(chi, root))
    return (b, coupling, background, n), root, effective


def linear_growth(time=10., q=0.25):
    """Временной ход двух возмущений при B=2, λ=χ0=n=c=1."""
    params, _, energy = auxiliary_vacuum()
    values = dict(zip(params, (2, 1, 1, 1)))
    n = params[-1]
    omega = np.sqrt(float(energy.diff(n).subs(values)))
    extra = float((2*n*energy.diff(n, 2)).subs(values))
    squared = np.roots([1, -(2*q+extra+4*omega**2), q*(q+extra)])
    if min(squared) >= 0:
        raise ValueError("Указанная мода не растёт.")
    rate = np.sqrt(-min(squared))
    ratio = 2*omega*rate/(q+rate**2)

    def derivatives(t, state):
        u, v, du, dv = state
        return (du, dv, -(q+extra)*u-2*omega*dv, -q*v+2*omega*du)

    sol = solve_ivp(derivatives, (0, time), [1, ratio, rate, ratio*rate],
                    rtol=1e-11, atol=1e-13, method="DOP853")
    if not sol.success:
        raise ArithmeticError(sol.message)
    return rate, sol.y[0, -1]


def neutral_terms(order):
    """Степени R, R*, L, L* при общем фазовом сдвиге и смене наблюдателя."""
    if order % 2:
        return []
    half = order//2
    return [(i, half-i, half-i, i) for i in range(half+1)]


def vacuum_coefficient(energy, variables, hbar):
    """Четыре подготовки для определения комплексной частоты смешивания."""
    r, rc, l, lc = variables
    eps = sp.Symbol("epsilon", positive=True)

    def value(phase):
        return energy.subs({r: eps, rc: eps, l: eps*phase, lc: eps*sp.conjugate(phase)})

    difference = value(1)-value(-1)+sp.I*(value(-sp.I)-value(sp.I))
    return sp.limit(sp.expand(difference)/(4*hbar*eps**2), eps, 0)



def common_phase_action():
    """Вариация локального квадратичного действия по сопряжённым амплитудам."""
    u, v = sp.symbols("u v", real=True)
    hbar, zr, zl = sp.symbols("hbar Z_R Z_L", positive=True)
    r, rc, l, lc, coefficient, conjugate = (
        sp.Function(name)(u, v) for name in ("R", "Rc", "L", "Lc", "C", "Cc"))
    energy = coefficient*rc*l+conjugate*lc*r
    density = sp.I*hbar*(zr*(rc*r.diff(v)-r*rc.diff(v))
                        +zl*(lc*l.diff(u)-l*lc.diff(u)))-energy

    def equation(field, direction):
        return sp.expand(density.diff(field)
                         -density.diff(field.diff(direction)).diff(direction))

    first, second = equation(rc, v), equation(lc, u)
    dr = sp.solve(first, r.diff(v))[0]
    dl = sp.solve(second, l.diff(u))[0]
    right = sp.expand(2*sp.I*hbar*zl*first.diff(u).subs(l.diff(u), dl))
    left = sp.expand(2*sp.I*hbar*zr*second.diff(v).subs(r.diff(v), dr))
    return ((u, v, hbar, zr, zl), (r, rc, l, lc), (coefficient, conjugate),
            energy, (first, second), (right, left))



def mass_scale():
    """Показатели c, ħ и G для размерности массы."""
    dimensions = sp.Matrix([[0, 1, -1], [1, 2, 3], [-1, -1, -2]])
    return tuple(dimensions.inv()*sp.Matrix([1, 0, 0]))


def probe_scaling():
    """Абсолютная энергия, относительная скорость и чувствительности."""
    rest, p, c, s, r, scale = sp.symbols("C0 p c s r scale", positive=True)
    energy = sp.sqrt((s*rest)**2+(c*r*p)**2)
    beta = energy.diff(p)/(c*r)
    values = (energy, beta, s*sp.sqrt(1-beta**2),
              energy.diff(s)/energy, energy.diff(r)/energy)
    changed = [sp.simplify(value.subs({rest: scale*rest, p: scale*p})/value)
               for value in values]
    return scale, tuple(changed)


if __name__ == "__main__":
    print("Свёртки", opposite_contractions())
    for row in zip(*radial_sample()):
        print("r, v, I, энергия вещества", *row)
    print("Темп роста и множитель за десять отсчётов", *linear_growth())
