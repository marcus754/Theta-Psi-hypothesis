"""Ограниченная проверка второй вариации энергии стационарной звезды."""

import numpy as np
from scipy.integrate import simpson

from стационарная_звезда_скалярного_действия import (
    _coefficients,
    solve_sequence,
)


def fixed_charge_energy(state, variation=(1.0, 1.0, 1.0)):
    """Энергия при фиксированном заряде для трёх пробных деформаций.

    variation=(alpha, beta, scale): alpha умножает u=-ln(s), beta —
    амплитуду φ, scale растягивает радиус.
    """
    alpha, beta, scale = map(float, variation)
    if min(alpha, beta, scale) <= 0:
        raise ValueError("Параметры деформации должны быть положительными")

    radius = state["radius"]
    amplitude = state["amplitude"]
    amplitude_r = state["amplitude_r"]
    u = alpha*state["u"]
    u_r = alpha*state["u_r"]
    _, _, h, ct, cs, cm, *_ = _coefficients(u)
    q_r = h*u_r

    inertia = 4*np.pi*scale**3*simpson(
        radius**2*ct*(beta*amplitude)**2, x=radius,
    )
    spatial = 2*np.pi*simpson(
        radius**2*(
            scale*q_r**2
            +scale*cs*(beta*amplitude_r)**2
            +scale**3*cm*(beta*amplitude)**2
        ),
        x=radius,
    )
    tail = (
        2*np.pi*alpha**2*scale*state["exterior_strength"]**2
        / radius[-1]
    )
    return float(spatial+tail+state["charge"]**2/(2*inertia))


def scaling_curvature(state, step=2e-3):
    """Градиент и гессиан энергии в трёхмерном пробном подпространстве."""
    if step <= 0 or step >= 0.1:
        raise ValueError("Нужен малый положительный шаг")
    center = np.ones(3)
    base = fixed_charge_energy(state, center)
    gradient = np.empty(3)
    hessian = np.empty((3, 3))
    for i in range(3):
        shift = np.zeros(3)
        shift[i] = step
        above = fixed_charge_energy(state, center+shift)
        below = fixed_charge_energy(state, center-shift)
        gradient[i] = (above-below)/(2*step)
        hessian[i, i] = (above-2*base+below)/step**2
    for i in range(3):
        for j in range(i):
            first = np.zeros(3)
            second = np.zeros(3)
            first[i] = step
            second[j] = step
            mixed = (
                fixed_charge_energy(state, center+first+second)
                -fixed_charge_energy(state, center+first-second)
                -fixed_charge_energy(state, center-first+second)
                +fixed_charge_energy(state, center-first-second)
            )/(4*step**2)
            hessian[i, j] = hessian[j, i] = mixed
    return dict(
        energy=base,
        gradient=gradient,
        hessian=hessian,
        eigenvalues=np.linalg.eigvalsh(hessian),
    )


if __name__ == "__main__":
    values = [0.05, 0.10, 0.15, 0.18, 0.20, 0.30, 0.50, 0.75, 0.90, 0.99]
    for state in solve_sequence(values, include_profiles=True):
        result = scaling_curvature(state)
        print(state["central_q"], result["eigenvalues"])
