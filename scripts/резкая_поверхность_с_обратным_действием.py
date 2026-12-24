"""Сокращение локализованного фазового заряда Ψ до резкой поверхности.

Проверка текущего однополевого кандидата. Поверхность здесь служит только
приближением Ψ, а не независимым от Θ источником. Не установленная модель
гипотезы.
"""

import numpy as np
from scipy.integrate import solve_ivp

from сферическая_эволюция_скалярного_действия import coefficients


class CoupledSurface:
    def __init__(self, cells=500, outer=100.0, kappa=1.0, c=1.0):
        if cells < 32 or min(outer, kappa, c) <= 0:
            raise ValueError("Нужны положительные параметры и не менее 32 ячеек")
        self.cells, self.outer = cells, outer
        self.kappa, self.c = kappa, c
        self.dr = outer/cells
        edges = np.linspace(0, outer, cells+1)
        self.radius = (edges[:-1]+edges[1:])/2
        self.volume = 4*np.pi*np.diff(edges**3)/3
        self.area = 4*np.pi*edges[1:-1]**2

    def interpolate(self, values, surface):
        index = np.searchsorted(self.radius, surface)-1
        index = max(0, min(index, self.cells-2))
        weight = (surface-self.radius[index])/self.dr
        value = (1-weight)*values[index]+weight*values[index+1]
        derivative = (values[index+1]-values[index])/self.dr
        return value, index, weight, derivative

    def shell_values(self, q, momentum, rest_mass):
        n, _, _, _, dn, *_ = coefficients()(q)
        s = (1-q)/(1+q)
        ds = -2/(1+q)**2
        energy = np.sqrt(
            rest_mass**2*self.c**4*s**2
            +momentum**2*self.c**2/n**2
        )
        derivative_q = (
            rest_mass**2*self.c**4*s*ds
            -momentum**2*self.c**2*dn/n**3
        )/energy
        speed = momentum*self.c**2/(n**2*energy)
        return energy, derivative_q, speed

    def rhs(self, _, state, rest_mass):
        count = self.cells
        q = state[:count]
        field_momentum = state[count:2*count]
        surface, shell_momentum = state[-2:]
        n, _, _, _, dn, *_ = coefficients()(q)
        gradient = np.diff(q)/self.dr
        weighted = np.concatenate(([0.0], self.area*gradient, [0.0]))
        laplace = np.diff(weighted)/self.volume
        q_t = self.c**2*field_momentum/(self.kappa*n**2)
        momentum_t = (
            self.kappa*laplace
            +self.c**2*field_momentum**2*dn/(self.kappa*n**3)
        )
        local_q, index, weight, local_gradient = self.interpolate(q, surface)
        _, shell_q, surface_t = self.shell_values(
            local_q, shell_momentum, rest_mass,
        )
        momentum_t[index] -= shell_q*(1-weight)/self.volume[index]
        momentum_t[index+1] -= shell_q*weight/self.volume[index+1]
        shell_momentum_t = -shell_q*local_gradient
        return np.concatenate((
            q_t, momentum_t, [surface_t, shell_momentum_t],
        ))

    def energy(self, state, rest_mass):
        count = self.cells
        q = state[:count]
        field_momentum = state[count:2*count]
        surface, shell_momentum = state[-2:]
        n = coefficients()(q)[0]
        gradient = np.diff(q)/self.dr
        field = (
            np.sum(self.volume*self.c**2*field_momentum**2
                   /(2*self.kappa*n**2))
            +np.sum(self.area*self.dr*self.kappa*gradient**2/2)
        )
        local_q = self.interpolate(q, surface)[0]
        shell = self.shell_values(local_q, shell_momentum, rest_mass)[0]
        return float(field+shell)

    def initial_state(self, surface=4.0, surface_q=0.5, local_speed=-0.3):
        """Мгновенно согласованный профиль q и входящий импульс поверхности."""
        if not 0 < surface_q < 1 or not -1 < local_speed < 0:
            raise ValueError("Нужны 0<surface_q<1 и -1<local_speed<0")
        n = coefficients()(surface_q)[0]
        s = (1-surface_q)/(1+surface_q)
        factor = 1/np.sqrt(1-local_speed**2)
        momentum_per_mass = s*n*local_speed*factor/self.c
        energy_per_mass = np.sqrt(
            self.c**4*s**2
            +momentum_per_mass**2*self.c**2/n**2
        )
        dn = coefficients()(surface_q)[4]
        ds = -2/(1+surface_q)**2
        shell_q_per_mass = (
            self.c**4*s*ds
            -momentum_per_mass**2*self.c**2*dn/n**3
        )/energy_per_mass
        rest_mass = (
            -4*np.pi*self.kappa*surface*surface_q/shell_q_per_mass
        )
        shell_momentum = rest_mass*momentum_per_mass
        q = np.where(
            self.radius < surface,
            surface_q,
            surface_q*surface/self.radius,
        )
        state = np.concatenate((
            q, np.zeros(self.cells), [surface, shell_momentum],
        ))
        return state, float(rest_mass), float(surface_q*surface)

    def observe(self, state, rest_mass, exterior_strength):
        q = state[:self.cells]
        surface, momentum = state[-2:]
        local_q = self.interpolate(q, surface)[0]
        shell_energy, _, speed = self.shell_values(local_q, momentum, rest_mass)
        benchmark_q = exterior_strength/surface
        return dict(
            surface=float(surface), q=float(local_q),
            rate=float((1-local_q)/(1+local_q)), speed=float(speed),
            benchmark_q=float(benchmark_q),
            benchmark_residual=float(local_q-benchmark_q),
            shell_energy=float(shell_energy),
        )


def evolve_coupled_surface(
    cells=500, outer=100.0, end=80.0, samples=81, rtol=1e-8,
):
    model = CoupledSurface(cells=cells, outer=outer)
    initial, rest_mass, exterior_strength = model.initial_state()
    solution = solve_ivp(
        lambda time, state: model.rhs(time, state, rest_mass),
        (0, end), initial, method="DOP853", rtol=rtol, atol=rtol/100,
        max_step=model.dr/5, dense_output=True,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    times = np.linspace(0, end, samples)
    states = solution.sol(times).T
    energy0 = model.energy(initial, rest_mass)
    history = []
    energy_error = 0.0
    for time, state in zip(times, states):
        row = model.observe(state, rest_mass, exterior_strength)
        row["time"] = float(time)
        history.append(row)
        energy_error = max(
            energy_error, abs(model.energy(state, rest_mass)/energy0-1),
        )
    return dict(
        rest_mass=rest_mass, exterior_strength=exterior_strength,
        energy=energy0, energy_error=energy_error,
        initial=history[0], final=history[-1], history=history,
    )


if __name__ == "__main__":
    result = evolve_coupled_surface()
    print({key: value for key, value in result.items() if key != "history"})
