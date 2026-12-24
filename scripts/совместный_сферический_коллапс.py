"""Коллапс комплексного Ψ с пересчётом сферических связей Θ.

Используются единицы c=G=1 и площадной радиус. Переменные Θ не эволюционируют
как свободные волны: радиальный перенос a и темп s решаются из Ψ на каждом
временном слое. Это численный эталон области соответствия, не сильнополевое
завершение гипотезы.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


class ConstrainedCollapse:
    def __init__(
        self, cells=320, outer=30.0, field_mass=0.0, gravitation=1.0,
    ):
        if cells < 64 or min(outer, gravitation) <= 0 or field_mass < 0:
            raise ValueError("Нужны положительный радиус и не менее 64 узлов")
        self.cells = cells
        self.outer = outer
        self.field_mass = field_mass
        self.gravitation = gravitation
        # Комплексное Ψ равно двум действительным компонентам с одинаковой
        # нормировкой, поэтому источник вдвое больше однокомпонентной записи.
        self.coupling = 4*np.pi*gravitation
        self.radius = np.linspace(0.0, outer, cells)
        self.dr = self.radius[1]

    def unpack(self, state):
        return state.reshape(4, self.cells)

    def constraints(self, state):
        """Решить энергетическую связь и получить физический темп."""
        field_1, momentum_1, field_2, momentum_2 = self.unpack(state)
        phi_1 = self.derivative(field_1)
        phi_2 = self.derivative(field_2)
        phi_1[0] = phi_2[0] = 0.0
        density = (
            phi_1**2+momentum_1**2+phi_2**2+momentum_2**2
        )
        radial_scale = np.ones(self.cells)
        for index in range(self.cells-1):
            radius = self.radius[index]
            next_radius = self.radius[index+1]
            middle = 0.5*(radius+next_radius)
            q_left = density[index]
            q_right = density[index+1]
            q_middle = 0.5*(q_left+q_right)
            field_squared_left = field_1[index]**2+field_2[index]**2
            field_squared_right = field_1[index+1]**2+field_2[index+1]**2
            field_squared_middle = 0.5*(
                field_squared_left+field_squared_right
            )
            value = radial_scale[index]

            def derivative(r, a, q, field_squared):
                if r == 0:
                    return 0.0
                massive = a*a*self.field_mass**2*field_squared
                return a*((1-a*a)/(2*r)+self.coupling*r*(q+massive))

            k1 = derivative(radius, value, q_left, field_squared_left)
            k2 = derivative(
                middle, value+self.dr*k1/2, q_middle, field_squared_middle,
            )
            k3 = derivative(
                middle, value+self.dr*k2/2, q_middle, field_squared_middle,
            )
            k4 = derivative(
                next_radius, value+self.dr*k3, q_right, field_squared_right,
            )
            radial_scale[index+1] = value+self.dr*(k1+2*k2+2*k3+k4)/6
            if not np.isfinite(radial_scale[index+1]):
                raise FloatingPointError("Связь Θ потеряла конечность")

        integrand = np.zeros(self.cells)
        integrand[1:] = (
            (radial_scale[1:]**2-1)/(2*self.radius[1:])
            +self.coupling*self.radius[1:]*density[1:]
            -self.coupling*self.radius[1:]*radial_scale[1:]**2
            *self.field_mass**2*(field_1[1:]**2+field_2[1:]**2)
        )
        primitive = np.zeros(self.cells)
        primitive[1:] = np.cumsum(
            self.dr*(integrand[:-1]+integrand[1:])/2,
        )
        log_rate = primitive-primitive[-1]-np.log(radial_scale[-1])
        rate = np.exp(log_rate)
        compactness = 1-1/radial_scale**2
        return radial_scale, rate, compactness

    def derivative(self, values):
        result = np.gradient(values, self.dr, edge_order=2)
        result[2:-2] = (
            values[:-4]-8*values[1:-3]+8*values[3:-1]-values[4:]
        )/(12*self.dr)
        return result

    def rhs(self, _, state):
        fields = self.unpack(state)
        radial_scale, rate, _ = self.constraints(state)
        speed = rate/radial_scale
        result = np.zeros_like(fields)
        for field_index, momentum_index in ((0, 1), (2, 3)):
            field = fields[field_index]
            radial_gradient = self.derivative(field)
            radial_gradient[0] = 0.0
            momentum = fields[momentum_index]
            result[field_index] = speed*momentum
            flux = self.radius**2*speed*radial_gradient
            result[momentum_index, 1:] = (
                self.derivative(flux)[1:]/self.radius[1:]**2
                -rate[1:]*radial_scale[1:]*self.field_mass**2*field[1:]
            )
            result[momentum_index, 0] = (
                3*speed[0]*radial_gradient[1]/self.dr
                -rate[0]*radial_scale[0]*self.field_mass**2*field[0]
            )
            result[field_index, -1] = 0.0
            result[momentum_index, -1] = 0.0
        return result.ravel()

    def initial_state(
        self, amplitude=0.035, center=9.0, width=1.4, phase_wave=0.8,
    ):
        if min(amplitude, center, width) <= 0 or center+4*width >= self.outer:
            raise ValueError("Начальный слой должен лежать внутри сетки")
        radius = self.radius
        envelope = amplitude*np.exp(-((radius-center)/width)**2)
        field_1 = envelope*np.cos(phase_wave*radius)
        field_2 = envelope*np.sin(phase_wave*radius)
        gradient_1 = self.derivative(field_1)
        gradient_2 = self.derivative(field_2)
        momentum_1 = gradient_1.copy()
        momentum_2 = gradient_2.copy()
        nonzero = radius > 0
        momentum_1[nonzero] += field_1[nonzero]/radius[nonzero]
        momentum_2[nonzero] += field_2[nonzero]/radius[nonzero]
        for values in (field_1, momentum_1, field_2, momentum_2):
            values[0] = 0.0
            values[-1] = 0.0
        return np.vstack(
            (field_1, momentum_1, field_2, momentum_2),
        ).ravel()

    def reconstruct_fields(self, state):
        return self.unpack(state)[[0, 2]]

    def momentum_constraint_residual(self, state, step=1e-6):
        """Невязка потоковой связи по направленной производной решения."""
        radial_scale, rate, _ = self.constraints(state)
        state_rate = self.rhs(0.0, state)
        shifted_scale = self.constraints(state+step*state_rate)[0]
        scale_rate = (shifted_scale-radial_scale)/step
        field_1, momentum_1, field_2, momentum_2 = self.unpack(state)
        gradient_1 = self.derivative(field_1)
        gradient_2 = self.derivative(field_2)
        expected = 8*np.pi*self.gravitation*self.radius*rate*(
            gradient_1*momentum_1+gradient_2*momentum_2
        )
        interior = slice(1, -1)
        normalization = max(
            float(np.max(np.abs(scale_rate[interior]))),
            float(np.max(np.abs(expected[interior]))),
        )
        residual = float(np.max(np.abs(
            scale_rate[interior]-expected[interior],
        )))
        if normalization < 1e-6:
            return residual
        return residual/normalization

    def observe(self, state):
        radial_scale, rate, compactness = self.constraints(state)
        fields = self.reconstruct_fields(state)
        momenta = self.unpack(state)[[1, 3]]
        charge_density = self.radius**2*(
            fields[0]*momenta[1]-fields[1]*momenta[0]
        )
        charge = 4*np.pi*np.trapz(charge_density, self.radius)
        orientation = 1.0 if charge >= 0 else -1.0
        oriented = orientation*charge_density
        positive = np.maximum(oriented, 0.0)
        negative = np.maximum(-oriented, 0.0)
        shell = 0.5*self.dr*(positive[:-1]+positive[1:])
        cumulative = np.concatenate(([0.0], np.cumsum(shell)))
        total_positive = cumulative[-1]
        opposite = np.trapz(negative, self.radius)
        quantiles = {}
        for fraction in (0.5, 0.9, 0.99):
            shell_radius = float(np.interp(
                fraction*total_positive, cumulative, self.radius,
            ))
            shell_rate = float(np.interp(shell_radius, self.radius, rate))
            shell_compactness = float(np.interp(
                shell_radius, self.radius, compactness,
            ))
            quantiles[fraction] = {
                "radius": shell_radius,
                "rate": shell_rate,
                "chi": float(-np.log(shell_rate)),
                "compactness": shell_compactness,
                "limit_gap": float(
                    shell_radius*(1-shell_compactness)
                ),
                "enclosed_mass": float(
                    0.5*shell_radius*shell_compactness
                ),
            }
        mass_profile = 0.5*self.radius*compactness
        mass_profile = np.maximum.accumulate(mass_profile)
        mass = mass_profile[-1]
        mass_quantiles = {}
        for fraction in (0.5, 0.9, 0.99):
            shell_radius = float(np.interp(
                fraction*mass, mass_profile, self.radius,
            ))
            shell_rate = float(np.interp(shell_radius, self.radius, rate))
            shell_compactness = float(np.interp(
                shell_radius, self.radius, compactness,
            ))
            mass_quantiles[fraction] = {
                "radius": shell_radius,
                "rate": shell_rate,
                "chi": float(-np.log(shell_rate)),
                "compactness": shell_compactness,
                "limit_gap": float(
                    shell_radius*(1-shell_compactness)
                ),
                "enclosed_mass": float(fraction*mass),
            }
        return {
            "minimum_rate": float(np.min(rate)),
            "central_rate": float(rate[0]),
            "maximum_compactness": float(np.max(compactness)),
            "mass": float(mass),
            "charge": float(charge),
            "charge_quantiles": quantiles,
            "mass_quantiles": mass_quantiles,
            "opposite_charge_fraction": float(
                opposite/max(total_positive+opposite, 1e-30)
            ),
            "maximum_chi": float(np.max(-np.log(rate))),
            "momentum_constraint_residual":
                self.momentum_constraint_residual(state),
            "finite": bool(
                np.all(np.isfinite(radial_scale))
                and np.all(np.isfinite(rate))
            ),
        }


def evolve_state(model, initial, end=8.0, samples=41, rtol=2e-6):
    if samples < 3:
        raise ValueError("Нужно не менее трёх временных отсчётов")
    initial_observation = model.observe(initial)
    solution = solve_ivp(
        model.rhs,
        (0.0, end),
        initial,
        method="DOP853",
        rtol=rtol,
        atol=rtol/100,
        max_step=model.dr/4,
        dense_output=True,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    times = np.linspace(0.0, end, samples)
    history = []
    for time, state in zip(times, solution.sol(times).T):
        row = model.observe(state)
        row["time"] = float(time)
        history.append(row)
    fit_start = min(max(1, samples//2), samples-2)
    fit_times = times[fit_start:]
    fit_rates = np.array([
        row["minimum_rate"] for row in history[fit_start:]
    ])
    slope = np.polyfit(fit_times, np.log(fit_rates), 1)[0]
    mass0 = initial_observation["mass"]
    charge0 = initial_observation["charge"]
    return {
        "initial": initial_observation,
        "final": history[-1],
        "history": history,
        "late_rate_scale": float(-1/slope) if slope < 0 else np.inf,
        "mass_error": float(max(
            abs(row["mass"]/mass0-1) for row in history
        )),
        "charge_error": float(max(
            abs(row["charge"]/charge0-1) for row in history
        )),
    }


def evolve_constrained(
    cells=320,
    outer=30.0,
    end=8.0,
    amplitude=0.035,
    field_mass=0.0,
    gravitation=1.0,
    samples=41,
    rtol=2e-6,
):
    model = ConstrainedCollapse(
        cells=cells, outer=outer, field_mass=field_mass,
        gravitation=gravitation,
    )
    initial = model.initial_state(amplitude=amplitude)
    return evolve_state(model, initial, end=end, samples=samples, rtol=rtol)


if __name__ == "__main__":
    result = evolve_constrained()
    print("Начало:", result["initial"])
    print("Конец:", result["final"])
