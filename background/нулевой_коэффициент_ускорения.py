"""Начальные сферические данные при ca=0 и нулевом следе деформации."""

import numpy as np
from scipy.integrate import quad, solve_ivp

from .конечный_источник_с_переносом import shell_profile


def shell_state(amplitude=.4, *, tolerance=1e-10, step=.005):
    """Компактный вещественный профиль Ψ, нормальная производная равна z'."""
    inner, outer = .6, .9

    def matter(radius):
        z, gradient, _ = shell_profile(radius, radius=outer, left=inner)
        return amplitude * float(z), amplitude * float(gradient)

    def constraints(radius, state):
        shear_charge, inverse_length_squared = state
        z, gradient = matter(radius)
        shear = shear_charge/radius**3
        density = ((1+inverse_length_squared)*gradient**2 + z**2)/2
        return [
            radius**3*gradient**2/4,
            (1-inverse_length_squared)/radius - radius*(6*shear**2+density)/2,
        ]

    shell = solve_ivp(constraints, (inner, outer), (0., 1.), method='DOP853',
                      rtol=tolerance, atol=tolerance/100, max_step=step, dense_output=True)
    if not shell.success:
        raise RuntimeError(shell.message)
    charge, edge_inverse = shell.y[:, -1]
    mass = outer*(1-edge_inverse+charge**2/outer**4)/2

    def vacuum_inverse(radius):
        return 1-2*mass/radius+charge**2/radius**4

    def lapse_equation(radius, state):
        lapse, flux = state
        shear_charge, inverse_length_squared = shell.sol(radius)
        z, gradient = matter(radius)
        spatial_inverse = np.sqrt(inverse_length_squared)
        coefficient = 6*(shear_charge/radius**3)**2 + (2*gradient**2-z**2)/4
        return (flux/(radius**2*spatial_inverse),
                radius**2*lapse*coefficient/spatial_inverse)

    minimum_at = max(outer, (2*charge**2/mass)**(1/3))
    minimum_inverse = min(np.min(shell.sol(np.linspace(inner, outer, 2000))[1]),
                          vacuum_inverse(minimum_at))
    if minimum_inverse <= 0:
        raise ValueError('Пространственный блок потерял положительность.')
    lapse = solve_ivp(lapse_equation, (inner, outer), (1., 0.), method='DOP853',
                      rtol=tolerance, atol=tolerance/100, dense_output=True)
    if not lapse.success:
        raise RuntimeError(lapse.message)

    # Для внешнего уравнения одно решение N₀=√u. Второе получается уменьшением порядка.
    edge_lapse, edge_flux = lapse.y[:, -1]
    edge_slope = 2*mass/outer**2-4*charge**2/outer**5
    edge_ratio = edge_lapse/np.sqrt(edge_inverse)
    wronskian = np.sqrt(edge_inverse)*edge_flux - outer**2*edge_slope*edge_lapse/2

    def vacuum_lapse_ratio(radius):
        integral = quad(lambda r: 1/(r*r*vacuum_inverse(r)**1.5), outer, radius,
                        epsabs=tolerance, epsrel=tolerance)[0]
        return edge_ratio + wronskian*integral

    lapse_infinity = vacuum_lapse_ratio(np.inf)
    shell_lapse = np.min(lapse.sol(np.linspace(inner, outer, 2000))[0])
    if min(shell_lapse, edge_ratio, lapse_infinity) <= 0:
        raise ValueError('Опорный отсчёт потерял положительность.')
    horizon_radius = 2*mass
    radii = (horizon_radius-.02, horizon_radius, horizon_radius+.02)
    if radii[0] <= outer:
        raise ValueError('Выбранные точки не лежат целиком вне источника.')
    outgoing = [np.sqrt(vacuum_inverse(radius))-charge/radius**2 for radius in radii]
    minimum_lapse_bound = min(shell_lapse, np.sqrt(minimum_inverse)*min(edge_ratio, lapse_infinity))
    return dict(mass=mass, shear_charge=charge, shell_edge=outer,
                minimum_inverse=minimum_inverse, minimum_lapse_bound=minimum_lapse_bound/lapse_infinity,
                lapse_at_zero=vacuum_lapse_ratio(horizon_radius)*charge/(horizon_radius**2*lapse_infinity),
                radii=radii, outgoing=outgoing)


if __name__ == '__main__':
    for settings in ({}, dict(tolerance=1e-12, step=.0025)):
        print(shell_state(**settings))
