"""Совместная сферическая динамика Θ и фазовой баротропной жидкости Ψ.

Используются площадной радиус и единицы c=1. Поля Θ задаются радиальной
связью для a и связью хода alpha. Вещество эволюционирует через сохраняемую
плотность D=a n W и радиальный градиент фазы Phi.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from стационарная_фазовая_жидкость import equation_of_state, solve_star


class CoupledPhaseFluid:
    def __init__(
        self, cells=320, outer=2.0, rest_mass=1.0, stiffness=1.0,
        gravitation=1.0, dissipation=10.0,
    ):
        if cells < 64 or min(
            outer, rest_mass, stiffness, gravitation, dissipation,
        ) <= 0:
            raise ValueError("Нужны положительные параметры и не менее 64 узлов")
        self.cells = cells
        self.outer = outer
        self.rest_mass = rest_mass
        self.stiffness = stiffness
        self.gravitation = gravitation
        self.dissipation = dissipation
        self.radius = np.linspace(0.0, outer, cells)
        self.dr = self.radius[1]

    def unpack(self, state):
        return state.reshape(2, self.cells)

    def derivative(self, values):
        result = np.gradient(values, self.dr, edge_order=2)
        result[2:-2] = (
            values[:-4]-8*values[1:-3]+8*values[3:-1]-values[4:]
        )/(12*self.dr)
        return result

    def cell_geometry(self):
        edges = np.empty(self.cells+1)
        edges[0] = 0.0
        edges[1:-1] = 0.5*(self.radius[:-1]+self.radius[1:])
        edges[-1] = self.outer
        volumes = (edges[1:]**3-edges[:-1]**3)/3.0
        return edges, volumes

    def primitives(self, conserved, phase_gradient, radial_scale):
        """Восстановить n, h, W и направленную внутрь скорость v."""
        q = np.maximum(conserved/radial_scale, 0.0)
        z = phase_gradient/radial_scale
        low = np.zeros_like(q)
        high = q.copy()
        for _ in range(52):
            density = 0.5*(low+high)
            chemical = self.rest_mass+2*self.stiffness*density
            lorentz = np.sqrt(1.0+(z/chemical)**2)
            value = density*lorentz-q
            high = np.where(value >= 0.0, density, high)
            low = np.where(value < 0.0, density, low)
        density = 0.5*(low+high)
        chemical = self.rest_mass+2*self.stiffness*density
        lorentz = np.sqrt(1.0+(z/chemical)**2)
        velocity = np.divide(
            z, chemical*lorentz, out=np.zeros_like(z),
            where=chemical*lorentz > 0.0,
        )
        inactive = conserved <= 0.0
        density[inactive] = 0.0
        lorentz[inactive] = 1.0
        velocity[inactive] = 0.0
        return density, chemical, lorentz, velocity

    def primitive_scalar(self, conserved, phase_gradient, radial_scale):
        """Быстрое обращение уравнения состояния в одной точке."""
        if conserved <= 0.0:
            return 0.0, self.rest_mass, 1.0
        q = conserved/radial_scale
        z = phase_gradient/radial_scale
        density = q/np.sqrt(
            1.0+(z/(self.rest_mass+2*self.stiffness*q))**2
        )
        for _ in range(8):
            chemical = self.rest_mass+2*self.stiffness*density
            lorentz = np.sqrt(1.0+(z/chemical)**2)
            slope = lorentz-2*self.stiffness*density*z**2/(
                lorentz*chemical**3
            )
            correction = (density*lorentz-q)/slope
            density = min(max(density-correction, 0.0), q)
        chemical = self.rest_mass+2*self.stiffness*density
        lorentz = np.sqrt(1.0+(z/chemical)**2)
        return density, chemical, lorentz

    def constraints(self, state):
        conserved, phase_gradient = self.unpack(state)
        geometric_mass = np.zeros(self.cells)

        def mass_slope(radius, mass, d_value, gradient):
            if radius == 0.0:
                return 0.0
            gap = 1.0-2.0*mass/radius
            if gap <= 0.0 or not np.isfinite(gap):
                raise FloatingPointError("Компактность достигла единицы")
            scale = 1.0/np.sqrt(gap)
            n, h, lorentz = self.primitive_scalar(d_value, gradient, scale)
            _, pressure, energy, _ = equation_of_state(
                h, self.rest_mass, self.stiffness,
            )
            density = (energy+pressure)*lorentz**2-pressure
            return 4*np.pi*self.gravitation*radius**2*density

        for index in range(self.cells-1):
            r0 = self.radius[index]
            r1 = self.radius[index+1]
            rm = 0.5*(r0+r1)
            step = r1-r0
            d0, d1 = conserved[index:index+2]
            g0, g1 = phase_gradient[index:index+2]
            dm, gm = 0.5*(d0+d1), 0.5*(g0+g1)
            value = geometric_mass[index]
            k1 = mass_slope(r0, value, d0, g0)
            k2 = mass_slope(rm, value+step*k1/2, dm, gm)
            k3 = mass_slope(rm, value+step*k2/2, dm, gm)
            k4 = mass_slope(r1, value+step*k3, d1, g1)
            geometric_mass[index+1] = value+step*(k1+2*k2+2*k3+k4)/6

        compactness = np.zeros(self.cells)
        compactness[1:] = 2*geometric_mass[1:]/self.radius[1:]
        if np.any(compactness >= 1.0) or not np.all(np.isfinite(compactness)):
            raise FloatingPointError("Компактность достигла единицы")
        radial_scale = 1.0/np.sqrt(1.0-compactness)

        n, h, lorentz, velocity = self.primitives(
            conserved, phase_gradient, radial_scale,
        )
        _, pressure, energy, sound = equation_of_state(
            h, self.rest_mass, self.stiffness,
        )
        radial_stress = (energy+pressure)*(lorentz**2-1.0)+pressure
        log_slope = np.zeros(self.cells)
        log_slope[1:] = (
            (radial_scale[1:]**2-1)/(2*self.radius[1:])
            +4*np.pi*self.gravitation*self.radius[1:]
            *radial_scale[1:]**2*radial_stress[1:]
        )
        primitive = np.zeros(self.cells)
        primitive[1:] = np.cumsum(
            np.diff(self.radius)*(log_slope[:-1]+log_slope[1:])/2,
        )
        log_rate = primitive-primitive[-1]-np.log(radial_scale[-1])
        rate = np.exp(log_rate)
        return {
            "radial_scale": radial_scale,
            "rate": rate,
            "number_density": n,
            "chemical_potential": h,
            "lorentz_factor": lorentz,
            "inward_velocity": velocity,
            "pressure": pressure,
            "energy_density": energy,
            "sound_speed_squared": sound,
            "compactness": compactness,
            "geometric_mass": geometric_mass,
        }

    def rhs(self, _, state):
        conserved, phase_gradient = self.unpack(state)
        data = self.constraints(state)
        scale = data["radial_scale"]
        rate = data["rate"]
        n = data["number_density"]
        h = data["chemical_potential"]
        lorentz = data["lorentz_factor"]
        velocity = data["inward_velocity"]
        flux = rate*n*lorentz*velocity
        spherical_flux = self.radius**2*flux
        result = np.zeros((2, self.cells))
        result[0, 1:] = self.derivative(spherical_flux)[1:]/self.radius[1:]**2
        result[0, 0] = 3.0*flux[1]/self.dr

        phase_rate = rate*h*lorentz
        active = conserved > max(float(np.max(conserved))*1e-12, 1e-15)
        if np.any(active):
            last = np.flatnonzero(active)[-1]
            phase_rate[last+1:] = phase_rate[last]
        result[1] = self.derivative(phase_rate)
        result[1, 0] = 0.0
        result[:, -1] = 0.0
        return result.ravel()

    def rhs_conservative(self, _, state):
        """Потоковая запись, точно сохраняющая число частиц на сетке."""
        conserved, phase_gradient = self.unpack(state)
        data = self.constraints(state)
        scale = data["radial_scale"]
        rate = data["rate"]
        n = data["number_density"]
        h = data["chemical_potential"]
        lorentz = data["lorentz_factor"]
        velocity = data["inward_velocity"]
        sound = np.sqrt(data["sound_speed_squared"])

        def limited_slopes(values):
            slopes = np.zeros_like(values)
            left = 1.5*(values[1:-1]-values[:-2])
            center = 0.5*(values[2:]-values[:-2])
            right = 1.5*(values[2:]-values[1:-1])
            same = (left*center > 0.0) & (center*right > 0.0)
            magnitude = np.minimum(
                np.abs(left), np.minimum(np.abs(center), np.abs(right)),
            )
            slopes[1:-1] = np.where(same, np.sign(center)*magnitude, 0.0)
            return slopes

        d_slope = limited_slopes(conserved)
        g_slope = limited_slopes(phase_gradient)
        d_left = np.maximum(conserved[:-1]+0.5*d_slope[:-1], 0.0)
        d_right = np.maximum(conserved[1:]-0.5*d_slope[1:], 0.0)
        g_left = phase_gradient[:-1]+0.5*g_slope[:-1]
        g_right = phase_gradient[1:]-0.5*g_slope[1:]
        scale_interface = 0.5*(scale[:-1]+scale[1:])
        rate_interface = 0.5*(rate[:-1]+rate[1:])
        left_values = self.primitives(d_left, g_left, scale_interface)
        right_values = self.primitives(d_right, g_right, scale_interface)
        n_left, h_left, w_left, v_left = left_values
        n_right, h_right, w_right, v_right = right_values
        sound_left = np.sqrt(equation_of_state(
            h_left, self.rest_mass, self.stiffness,
        )[3])
        sound_right = np.sqrt(equation_of_state(
            h_right, self.rest_mass, self.stiffness,
        )[3])
        particle_left = -rate_interface*n_left*w_left*v_left
        particle_right = -rate_interface*n_right*w_right*v_right
        phase_left = -rate_interface*h_left*w_left
        phase_right = -rate_interface*h_right*w_right
        signal_left = rate_interface/scale_interface*(
            np.abs(v_left)+sound_left
        )/(1.0+np.abs(v_left)*sound_left)
        signal_right = rate_interface/scale_interface*(
            np.abs(v_right)+sound_right
        )/(1.0+np.abs(v_right)*sound_right)
        interface_signal = np.maximum(signal_left, signal_right)
        # В точном гидростатическом состоянии v=0. Обычная вязкость Русанова
        # размывала бы такое равновесие, поэтому она включается плавно вместе
        # с движением вещества.
        moving = np.minimum(
            1.0, self.dissipation*np.maximum(
                np.abs(v_left), np.abs(v_right),
            ),
        )
        viscosity = interface_signal*moving
        particle_interface = 0.5*(particle_left+particle_right)
        particle_interface -= 0.5*viscosity*(d_right-d_left)
        phase_interface = 0.5*(phase_left+phase_right)
        phase_interface -= 0.5*viscosity*(g_right-g_left)

        edges, volumes = self.cell_geometry()
        widths = edges[1:]-edges[:-1]
        particle_edges = np.zeros(self.cells+1)
        particle_edges[1:-1] = particle_interface
        phase_edges = np.empty(self.cells+1)
        phase_edges[1:-1] = phase_interface
        phase_edges[0] = -rate[0]*h[0]*lorentz[0]
        phase_edges[-1] = -rate[-1]*h[-1]*lorentz[-1]

        result = np.zeros((2, self.cells))
        result[0] = -(
            edges[1:]**2*particle_edges[1:]
            -edges[:-1]**2*particle_edges[:-1]
        )/volumes
        result[1] = -(phase_edges[1:]-phase_edges[:-1])/widths
        result[1, 0] = 0.0
        return result.ravel()

    def stationary_state(self, central_potential=1.6):
        star = solve_star(
            central_potential, self.rest_mass, self.stiffness,
            self.gravitation, maximum_radius=self.outer,
            samples=max(4*self.cells, 800),
        )
        n = np.interp(
            self.radius, star.radius, star.number_density, right=0.0,
        )
        scale = np.interp(
            self.radius, star.radius, star.radial_scale,
            right=star.radial_scale[-1],
        )
        conserved = scale*n
        gradient = np.zeros(self.cells)
        conserved[-1] = 0.0
        return np.vstack((conserved, gradient)).ravel(), star

    def moving_state(self, central_potential=1.6, peak_velocity=0.05):
        if not 0.0 <= peak_velocity < 1.0:
            raise ValueError("Скорость должна лежать в [0, 1)")
        stationary, star = self.stationary_state(central_potential)
        conserved, _ = self.unpack(stationary)
        scale = np.interp(
            self.radius, star.radius, star.radial_scale,
            right=star.radial_scale[-1],
        )
        n = np.interp(
            self.radius, star.radius, star.number_density, right=0.0,
        )
        h = self.rest_mass+2*self.stiffness*n
        shape = np.zeros(self.cells)
        inside = self.radius < star.surface_radius
        x = self.radius[inside]/star.surface_radius
        shape[inside] = np.sin(np.pi*x/2)**2
        velocity = peak_velocity*shape
        lorentz = 1.0/np.sqrt(1.0-velocity**2)
        moved_conserved = scale*n*lorentz
        gradient = scale*h*lorentz*velocity
        gradient[~inside] = 0.0
        moved_conserved[-1] = gradient[-1] = 0.0
        return np.vstack((moved_conserved, gradient)).ravel(), star

    def observe(self, state):
        conserved, _ = self.unpack(state)
        data = self.constraints(state)
        edges, volumes = self.cell_geometry()
        signed_shell = 4*np.pi*volumes*conserved
        positive_shell = np.maximum(signed_shell, 0.0)
        negative = float(np.sum(np.maximum(-signed_shell, 0.0)))
        cumulative = np.concatenate(([0.0], np.cumsum(positive_shell)))
        positive_total = cumulative[-1]
        total = float(np.sum(signed_shell))
        compactness = data["compactness"]
        mass = data["geometric_mass"][-1]/self.gravitation
        quantiles = {}
        for fraction in (0.9, 0.99, 0.999):
            radius = float(np.interp(
                fraction*positive_total, cumulative, edges,
            ))
            quantiles[fraction] = {
                "radius": radius,
                "rate": float(np.interp(radius, self.radius, data["rate"])),
                "compactness": float(np.interp(
                    radius, self.radius, compactness,
                )),
            }
        return {
            "particle_number": float(total),
            "negative_particle_fraction": float(
                negative/max(positive_total+negative, 1e-30)
            ),
            "mass": float(mass),
            "central_rate": float(data["rate"][0]),
            "maximum_compactness": float(np.max(compactness)),
            "quantiles": quantiles,
        }


def evolve(
    model, state, end=1.0, samples=21, rtol=2e-6, conservative=True,
):
    initial = model.observe(state)
    right_hand_side = model.rhs_conservative if conservative else model.rhs
    solution = solve_ivp(
        right_hand_side, (0.0, end), state, method="DOP853", rtol=rtol,
        atol=rtol/100, max_step=model.dr/5, dense_output=True,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    history = []
    for time, values in zip(
        np.linspace(0.0, end, samples),
        solution.sol(np.linspace(0.0, end, samples)).T,
    ):
        row = model.observe(values)
        row["time"] = float(time)
        history.append(row)
    return {
        "initial": initial,
        "final": history[-1],
        "history": history,
        "particle_error": max(
            abs(row["particle_number"]/initial["particle_number"]-1)
            for row in history
        ),
        "mass_error": max(
            abs(row["mass"]/initial["mass"]-1) for row in history
        ),
    }


def evolve_conservative(model, state, end=1.0, samples=21, courant=0.2):
    """Трёхступенчатая потоковая эволюция с причинным ограничением шага."""
    if end <= 0.0 or samples < 2 or not 0.0 < courant <= 0.5:
        raise ValueError("Неверны время, число отсчётов или число Куранта")
    initial = model.observe(state)
    times = np.linspace(0.0, end, samples)
    history = []
    current = np.array(state, dtype=float, copy=True)
    time = 0.0
    failure = None
    for target in times:
        while time < target-1e-14:
            step = min(courant*np.min(np.diff(model.radius)), target-time)
            try:
                updated = conservative_step(model, current, time, step)
            except FloatingPointError as error:
                failure = str(error)
                break
            current = updated
            time += step
        if failure is not None:
            row = model.observe(current)
            row["time"] = float(time)
            history.append(row)
            break
        row = model.observe(current)
        row["time"] = float(target)
        history.append(row)
    return {
        "initial": initial,
        "final": history[-1],
        "history": history,
        "complete": failure is None,
        "failure": failure,
        "state": current,
        "particle_error": max(
            abs(row["particle_number"]/initial["particle_number"]-1)
            for row in history
        ),
        "mass_error": max(
            abs(row["mass"]/initial["mass"]-1) for row in history
        ),
    }


def conservative_step(model, state, time, step):
    """Один трёхступенчатый сохраняющий шаг."""
    first = state+step*model.rhs_conservative(time, state)
    second = 0.75*state+0.25*(
        first+step*model.rhs_conservative(time+step, first)
    )
    return state/3+2*(
        second+step*model.rhs_conservative(time+step/2, second)
    )/3


if __name__ == "__main__":
    fluid = CoupledPhaseFluid(cells=120)
    state, _ = fluid.moving_state(peak_velocity=0.03)
    result = evolve_conservative(fluid, state, end=0.1, samples=6)
    print("Начало:", result["initial"])
    print("Конец:", result["final"])
    print("Ошибки:", result["particle_error"], result["mass_error"])
