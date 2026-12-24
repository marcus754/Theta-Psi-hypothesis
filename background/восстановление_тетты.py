"""Восстановление местной формы по точным фазовым данным."""

from itertools import combinations_with_replacement

import sympy as sp


INDICES = tuple(combinations_with_replacement(range(4), 2))


def constraints(waves):
    """Уравнения на десять элементов симметричной матрицы."""
    return sp.Matrix([
        [k[i]*k[j]*(1 if i == j else 2) for i, j in INDICES]
        for k in waves
    ])


def square(matrix, v):
    return (v.T * matrix * v)[0]


def clock_form(waves, clock):
    kernel = constraints(waves).nullspace()
    if not kernel:
        raise ValueError("Общая форма исключена")
    if len(kernel) != 1:
        raise ValueError("Недостаточно независимых условий")
    h = sp.zeros(4)
    for (i, j), value in zip(INDICES, kernel[0]):
        h[i, j] = h[j, i] = value
    if not h.det():
        raise ValueError("Вырожденная форма")
    raw = h.inv()
    scale = square(raw, clock)
    if not scale:
        raise ValueError("Нулевой ход часов")
    q = raw/scale
    # Вдоль часов знак положителен. На дополнении требуется отрицательный.
    transverse = sp.Matrix.hstack(*(clock.T*q).nullspace())
    if not (transverse.T*q*transverse).is_negative_definite:
        raise ValueError("Неверные знаки или недопустимые часы")
    return q


def reflection(q, pairs):
    """Возвращает Θ и оператор обращения направления волны."""
    b = q.inv()
    equations = []
    for k, partner in pairs:
        plane = sp.Matrix.hstack(k, partner)
        if plane.rank() != 2 or square(b, k) or square(b, partner):
            raise ValueError("Нужны разные нулевые направления")
        equations.extend(v.T for v in plane.T.nullspace())
    if not equations:
        raise ValueError("Нет пар")
    axes = sp.Matrix.vstack(*equations).nullspace()
    if len(axes) != 1:
        raise ValueError("Нет единственной общей оси")
    w = axes[0]
    norm = square(b, w)
    if norm <= 0:
        raise ValueError("Ось не соответствует ходу часов")
    twice = 2*w*w.T/norm
    return twice-q, twice*b-sp.eye(4)


def mixing_matrices():
    """Изотропная проба с четырьмя компонентами Ψ."""
    from sympy.physics.matrices import msigma

    axes = [sp.kronecker_product(msigma(3), msigma(i)) for i in range(1, 4)]
    return axes, sp.kronecker_product(msigma(1), sp.eye(2))


def wave_equation(energy, cp, mass_energy):
    """Матрица уравнения свободной волны, импульсы умножены на c."""
    axes, flip = mixing_matrices()
    kinetic = sum((cp[i]*axes[i] for i in range(3)), sp.zeros(4))
    return energy*sp.eye(4) - kinetic - mass_energy*flip


def amplitude_change(b):
    """Преобразование вдоль первой оси для положительного b."""
    axes, _ = mixing_matrices()
    return ((b+1/b)*sp.eye(4)+(b-1/b)*axes[0])/2
