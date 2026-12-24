"""Вторая вариация сферического A₂ на ветви без фонового переноса."""

from functools import lru_cache

import numpy as np
import sympy as sp

from .сравнение_источников_равной_массы import XI, EPSILON


@lru_cache(None)
def quadratic_density():
    """Гессиан по (δq, ∂rδq, ∂tδq), q=(ln N, ln L, β, Re Ψ, Im Ψ).

    Декартовы компоненты Ψ заданы в системе, вращающейся с фазой фона.
    R=r, η=0; вариации N и β сохраняются. Фон не варьируется после
    дифференцирования. Общий положительный множитель 4π опущен.
    """
    r, n, l, a, lp, z, zp, w, xi, eps = sp.symbols('r N L a lp z zp w xi eps')
    variables = sp.symbols('dN dL b u v dNr dLr br ur vr dNt dLt bt ut vt')
    dn, dl, b, u, v, dnr, dlr, br, ur, vr, _, dlt, _, ut, vt = variables
    lapse = n * sp.exp(dn)
    length = l * sp.exp(dl)
    real = z + u
    f = 1 + xi * (real**2 + v**2) / 2
    fr = xi * (real * (zp + ur) + v * vr)
    ft = xi * (real * ut + v * vt)
    k1 = (dlt - b * (lp + dlr) - br) / lapse
    k2 = -b / (r * lapse)
    expansion = k1 + 2 * k2
    # Снимаем пространственную границу члена с трёхмерной кривизной.
    static = 2 * f * (length + 1 / length)
    static += (4*r*f*(a+dnr) + 4*r*fr + 2*r**2*(a+dnr)*fr) / length
    static += eps * f * r**2 * (a + dnr)**2 / length
    kinetic = -4*f*k1*k2 - 2*f*k2**2 - eps*f*expansion**2/(1-2*eps)
    kinetic -= 2 * expansion * (ft - b * fr) / lapse
    real_t = ut + w*v - b*(zp+ur)
    imag_t = vt - w*real - b*vr
    matter = ((real_t**2 + imag_t**2) / lapse**2
              - ((zp + ur)**2 + vr**2) / length**2 - real**2 - v**2) / 2
    density = lapse * (static + length * r**2 * (kinetic + matter))
    zero = dict.fromkeys(variables, 0)
    entries, positions = [], []
    for i, q in enumerate(variables):
        first = sp.diff(density, q)
        for j in range(i, len(variables)):
            entry = sp.diff(first, variables[j]).xreplace(zero)
            if entry != 0:
                entries.append(entry)
                positions.append((i, j))
    arguments = (r, n, l, a, lp, z, zp, w, xi, eps)
    return positions, sp.lambdify(arguments, entries, 'numpy', cse=True)


def hessians(solution, radii):
    nu, a, radial, z, zp = solution.sol(radii)
    lp = solution.sol(radii, 1)[2]
    positions, evaluate = quadratic_density()
    entries = evaluate(radii, np.exp(nu), np.exp(radial), a, lp, z, zp,
                       solution.p[0], XI, EPSILON)
    out = np.zeros((len(radii), 15, 15))
    for (i, j), values in zip(positions, entries):
        out[:, i, j] = out[:, j, i] = values
    return out
