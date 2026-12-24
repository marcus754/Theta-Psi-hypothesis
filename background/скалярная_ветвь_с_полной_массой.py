"""Стационарное Ψ в согласованной скалярной пробе, gamma=c=mu=1.

Исходный функционал и вариации описаны в «Причинном отражении».
Нового пространственного закона полного Θ этот расчёт не вводит.
"""

from dataclasses import dataclass
import json

import numpy as np
from scipy.integrate import cumulative_trapezoid, simpson, solve_bvp


def stationary_rhs(radius, fields, frequency, mass_frequency=1.):
    """Регулярная часть. Для прежней массивной ветви частота покоя единична."""
    phi, phi_prime, root_rate, rate_prime = fields
    omega = frequency[0]
    return np.array([
        phi_prime,
        -2*rate_prime/root_rate*phi_prime
        + (mass_frequency**2-omega**2/root_rate**4)*phi,
        rate_prime,
        (omega**2*phi**2/root_rate**3
         + root_rate*(phi_prime**2+mass_frequency**2*phi**2))/4,
    ])


def boundary_residual(left, right, frequency, amplitude, outer_radius):
    """Регулярный центр, затухание Ψ и вакуумный хвост v=1-a/r."""
    omega = frequency[0]
    decay = np.sqrt(max(1-omega**2, 1e-12))
    return np.array([
        left[0]-amplitude, left[1], left[3],
        right[1]+(decay+1/outer_radius)*right[0],
        right[2]+outer_radius*right[3]-1,
    ])


@dataclass
class BoundState:
    amplitude: float
    outer_radius: float
    solution: object

    def report(self):
        """Независимые интегральная энергия, дальний заряд и ход света."""
        radius = self.outer_radius*np.linspace(0, 1, 20001)**2
        phi, phi_prime, root_rate, rate_prime = self.solution.sol(radius)
        omega = float(self.solution.p[0])
        matter = (omega**2*phi**2/root_rate**2
                  + root_rate**2*(phi_prime**2+phi**2))/2
        interaction = 2*rate_prime**2
        tail_coefficient = self.outer_radius**2*rate_prime[-1]
        # За границей Ψ пренебрежимо; оставшийся градиентный хвост точен.
        exterior_energy = 8*np.pi*tail_coefficient**2/self.outer_radius
        energy = 4*np.pi*simpson(
            radius**2*(matter+interaction), x=radius
        )+exterior_energy
        far_energy = 8*np.pi*tail_coefficient
        charge_density = 4*np.pi*radius**2*omega*phi**2/root_rate**2
        charge = simpson(charge_density, x=radius)
        cumulative_charge = cumulative_trapezoid(
            charge_density, radius, initial=0
        )
        charge_radius = np.interp(.9*charge, cumulative_charge, radius)
        optical_time = cumulative_trapezoid(
            1/root_rate**2, radius, initial=0
        )
        boundary = boundary_residual(
            self.solution.y[:, 0], self.solution.y[:, -1],
            self.solution.p, self.amplitude, self.outer_radius,
        )
        return {
            "central_amplitude": self.amplitude,
            "frequency": omega,
            "central_rate": float(root_rate[0]**2),
            "energy": float(energy),
            "far_energy": float(far_energy),
            "relative_mass_gap": float((energy-far_energy)/energy),
            "charge": float(charge),
            "charge_radius_90": float(charge_radius),
            "light_time_to_charge_radius_90": float(np.interp(
                charge_radius, radius, optical_time
            )),
            "relative_matter_boundary_amplitude": float(
                abs(phi[-1])/self.amplitude
            ),
            "minimum_root_rate": float(root_rate.min()),
            "minimum_relative_amplitude": float(phi.min()/self.amplitude),
            "maximum_boundary_residual": float(abs(boundary).max()),
            "maximum_equation_residual": float(
                self.solution.rms_residuals.max()
            ),
            "nodes": int(len(self.solution.x)),
        }


def solve_bound_state(amplitude, outer_radius=120., tolerance=1e-10,
                      previous=None, max_nodes=30000):
    """Решить собственные вариационные уравнения пробного действия."""
    if amplitude <= 0 or outer_radius <= 0:
        raise ValueError("Амплитуда и внешний радиус должны быть положительны")
    radius = outer_radius*np.linspace(0, 1, 700)**2
    if previous is None:
        width = 3/np.sqrt(amplitude)
        phi = amplitude*np.exp(-(radius/width)**2)
        root_rate = 1-.7*amplitude/np.sqrt(1+(radius/width)**2)
        guess = np.array([
            phi, -2*radius/width**2*phi, root_rate,
            .7*amplitude*radius/width**2/(1+(radius/width)**2)**1.5,
        ])
        frequency = [max(.2, 1-.5*amplitude)]
    else:
        guess = previous.solution.sol(radius)
        guess[:2] *= amplitude/previous.amplitude
        frequency = previous.solution.p
    solution = solve_bvp(
        stationary_rhs,
        lambda a, b, p: boundary_residual(a, b, p, amplitude, outer_radius),
        radius, guess, p=frequency, S=np.diag([0, -2, 0, -2]),
        tol=tolerance, max_nodes=max_nodes,
    )
    if not solution.success:
        raise RuntimeError(f"Краевая задача не решена: {solution.message}")
    if not 0 < solution.p[0] < 1 or solution.y[2].min() <= 0:
        raise RuntimeError("Получена недопустимая ветвь частоты или хода")
    return BoundState(amplitude, outer_radius, solution)


def main():
    previous = None
    for amplitude in [.05, .1, .2, .4, .5, .65, .8, 1., 1.3, 1.7, 2.2]:
        previous = solve_bound_state(amplitude, previous=previous)
        print(json.dumps(previous.report(), ensure_ascii=False))


if __name__ == "__main__":
    main()
