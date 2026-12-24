"""Холодная звезда SLy: два численных представления эталона ОТО."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar


C = 299_792_458.0
G = 6.67430e-11
SOLAR_MASS = 1.98847e30


@dataclass(frozen=True)
class Star:
    radius: np.ndarray
    mass: np.ndarray
    density: np.ndarray
    pressure: np.ndarray
    enthalpy: np.ndarray
    lapse: np.ndarray
    surface_radius: float
    surface_mass: float
    compactness: float
    central_density: float
    formulation: str


class SlyEquationOfState:
    """Кусочно-политропная аппроксимация SLy в единицах СИ."""

    def __init__(self):
        # Read et al., Phys. Rev. D 79, 124032 (2009), таблица III.
        rho1 = 10.0**17.7
        rho2 = 1.0e18
        log_pressure1 = 34.384 - 1.0  # дин/см² -> Па
        core_gamma = np.array([3.005, 2.988, 2.851])
        crust_gamma = np.array([1.58424999, 1.28732904, 0.62223344, 1.35692395])
        crust_k_table = np.array([
            6.80109613e-9, 1.06186086e-6, 5.32696797e1, 3.99873692e-8,
        ])
        crust_boundaries = 1000.0*np.array([
            2.44033979e7, 3.78358138e11, 2.62780487e12,
        ])
        # В таблице коры P/c² и rho даны в г/см³. Здесь они переведены
        # соответственно в Па и кг/м³.
        crust_k = (
            crust_k_table*C**2*1000.0**(1.0-crust_gamma)
        )
        pressure1 = 10.0**log_pressure1
        core_k = np.empty(3)
        core_k[0] = pressure1/rho1**core_gamma[0]
        core_k[1] = pressure1/rho1**core_gamma[1]
        pressure2 = core_k[1]*rho2**core_gamma[1]
        core_k[2] = pressure2/rho2**core_gamma[2]
        transition = (crust_k[-1]/core_k[0])**(
            1.0/(core_gamma[0]-crust_gamma[-1])
        )
        self.boundaries = np.concatenate((
            [0.0], crust_boundaries, [transition, rho1, rho2, np.inf],
        ))
        self.gamma = np.concatenate((crust_gamma, core_gamma))
        self.k = np.concatenate((crust_k, core_k))
        self.energy_offset = np.zeros(7)
        for index in range(1, 7):
            rho = self.boundaries[index]
            lower = index-1
            previous = (
                1.0+self.energy_offset[lower]
                +self.k[lower]*rho**(self.gamma[lower]-1.0)
                /((self.gamma[lower]-1.0)*C**2)
            )
            current_internal = (
                self.k[index]*rho**(self.gamma[index]-1.0)
                /((self.gamma[index]-1.0)*C**2)
            )
            self.energy_offset[index] = previous-1.0-current_internal
        self.pressure_boundaries = self.pressure(self.boundaries[1:-1])
        self.enthalpy_boundaries = self.enthalpy(self.boundaries[1:-1])

    def _density_segment(self, density):
        return np.searchsorted(self.boundaries[1:-1], density, side="right")

    def pressure(self, density):
        rho = np.asarray(density, dtype=float)
        segment = self._density_segment(rho)
        return self.k[segment]*np.maximum(rho, 0.0)**self.gamma[segment]

    def mass_energy_density(self, density):
        rho = np.asarray(density, dtype=float)
        segment = self._density_segment(rho)
        pressure = self.pressure(rho)
        return rho*(1.0+self.energy_offset[segment])+pressure/(
            (self.gamma[segment]-1.0)*C**2
        )

    def enthalpy(self, density):
        rho = np.asarray(density, dtype=float)
        segment = self._density_segment(rho)
        pressure = self.pressure(rho)
        value = (
            1.0+self.energy_offset[segment]
            +self.gamma[segment]/(self.gamma[segment]-1.0)
            *pressure/(np.maximum(rho, 1e-300)*C**2)
        )
        return np.where(rho > 0.0, value, 1.0)

    def density_from_pressure(self, pressure):
        value = np.maximum(np.asarray(pressure, dtype=float), 0.0)
        segment = np.searchsorted(
            self.pressure_boundaries, value, side="right",
        )
        return (value/self.k[segment])**(1.0/self.gamma[segment])

    def density_from_enthalpy(self, enthalpy):
        value = np.maximum(np.asarray(enthalpy, dtype=float), 1.0)
        segment = np.searchsorted(
            self.enthalpy_boundaries, value, side="right",
        )
        numerator = (
            (value-1.0-self.energy_offset[segment])
            *(self.gamma[segment]-1.0)*C**2
        )
        return np.maximum(
            numerator/(self.gamma[segment]*self.k[segment]), 0.0,
        )**(1.0/(self.gamma[segment]-1.0))

    def sound_speed_squared(self, density):
        rho = np.asarray(density, dtype=float)
        segment = self._density_segment(rho)
        return self.gamma[segment]*self.pressure(rho)/(
            self.enthalpy(rho)*np.maximum(rho, 1e-300)*C**2
        )


def _central_start(eos, central_density, start):
    energy = float(eos.mass_energy_density(central_density))
    return 4.0*np.pi*energy*start**3/3.0


def _finish_star(eos, solution, central_density, formulation, samples):
    surface_radius = float(solution.t_events[0][0])
    radius = np.linspace(solution.t[0], surface_radius, samples)
    profiles = solution.sol(radius)
    mass, matter = profiles[:2]
    if formulation == "ОТО":
        pressure = np.maximum(matter, 0.0)
        density = eos.density_from_pressure(pressure)
        enthalpy = eos.enthalpy(density)
    else:
        enthalpy = np.exp(np.maximum(matter, 0.0))
        density = eos.density_from_enthalpy(enthalpy)
        pressure = eos.pressure(density)
    surface_mass = float(mass[-1])
    compactness = 2.0*G*surface_mass/(surface_radius*C**2)
    surface_lapse = np.sqrt(1.0-compactness)
    if formulation == "ОТО":
        relative_lapse = np.exp(profiles[2]-profiles[2, -1])
        lapse = surface_lapse*relative_lapse
    else:
        lapse = surface_lapse/enthalpy
    return Star(
        radius, mass, density, pressure, enthalpy, lapse,
        surface_radius, surface_mass, compactness, central_density,
        formulation,
    )


def solve_tov(central_density, eos=None, samples=600):
    """Независимый эталон ОТО в переменных (m, P)."""
    eos = eos or SlyEquationOfState()
    start = 0.1
    central_pressure = float(eos.pressure(central_density))
    initial_mass = _central_start(eos, central_density, start)

    def rhs(radius, state):
        mass, pressure, _ = state
        density = float(eos.density_from_pressure(max(pressure, 0.0)))
        energy = float(eos.mass_energy_density(density))
        gap = radius-2.0*G*mass/C**2
        pull = mass+4.0*np.pi*radius**3*pressure/C**2
        pressure_slope = -G*(energy+pressure/C**2)*pull/(radius*gap)
        lapse_slope = G*pull/(C**2*radius*gap)
        return 4.0*np.pi*radius**2*energy, pressure_slope, lapse_slope

    def surface(_, state):
        return state[1]

    surface.terminal = True
    surface.direction = -1
    solution = solve_ivp(
        rhs, (start, 50_000.0), (initial_mass, central_pressure, 0.0),
        events=surface, dense_output=True, rtol=2e-9,
        atol=(1e15, 1e17, 1e-12), max_step=10.0,
    )
    if not solution.success or not solution.t_events[0].size:
        raise RuntimeError("Эталон ОТО не нашёл поверхность звезды")
    return _finish_star(eos, solution, central_density, "ОТО", samples)


def solve_phase_rewrite_of_tov(central_density, eos=None, samples=600):
    """Эталон ОТО, переписанный через фазовую энтальпию; не теория Θ–Ψ."""
    eos = eos or SlyEquationOfState()
    start = 0.1
    central_log_enthalpy = float(np.log(eos.enthalpy(central_density)))
    initial_mass = _central_start(eos, central_density, start)

    def rhs(radius, state):
        mass, log_enthalpy = state
        enthalpy = np.exp(max(log_enthalpy, 0.0))
        density = float(eos.density_from_enthalpy(enthalpy))
        pressure = float(eos.pressure(density))
        energy = float(eos.mass_energy_density(density))
        gap = radius-2.0*G*mass/C**2
        pull = mass+4.0*np.pi*radius**3*pressure/C**2
        enthalpy_slope = -G*pull/(C**2*radius*gap)
        return 4.0*np.pi*radius**2*energy, enthalpy_slope

    def surface(_, state):
        return state[1]

    surface.terminal = True
    surface.direction = -1
    solution = solve_ivp(
        rhs, (start, 50_000.0), (initial_mass, central_log_enthalpy),
        events=surface, dense_output=True, rtol=2e-9,
        atol=(1e15, 1e-12), max_step=10.0,
    )
    if not solution.success or not solution.t_events[0].size:
        raise RuntimeError("Фазовая запись не нашла поверхность звезды")
    return _finish_star(
        eos, solution, central_density, "фазовая перезапись ОТО", samples,
    )


def density_for_mass(target_solar_mass, eos=None):
    eos = eos or SlyEquationOfState()

    def residual(log_density):
        star = solve_phase_rewrite_of_tov(
            10.0**log_density, eos, samples=80,
        )
        return star.surface_mass/SOLAR_MASS-target_solar_mass

    return 10.0**brentq(residual, 17.7, 18.3, xtol=2e-9)


def maximum_mass(eos=None):
    eos = eos or SlyEquationOfState()

    def objective(log_density):
        star = solve_phase_rewrite_of_tov(
            10.0**log_density, eos, samples=80,
        )
        return -star.surface_mass

    result = minimize_scalar(
        objective, bounds=(17.7, 18.8), method="bounded",
        options={"xatol": 2e-6},
    )
    density = 10.0**result.x
    return density, solve_phase_rewrite_of_tov(density, eos)


def exterior_rate(star, radius):
    """Ход процессов Θ снаружи звезды в области соответствия ОТО."""
    value = np.asarray(radius, dtype=float)
    if np.any(value < star.surface_radius):
        raise ValueError("Внешний закон применим только над поверхностью")
    gravitational_radius = 2.0*G*star.surface_mass/C**2
    return np.sqrt(1.0-gravitational_radius/value)


def redshift_to_infinity(rate):
    """Красное смещение частоты сигнала из области с заданным ходом Θ."""
    value = np.asarray(rate, dtype=float)
    if np.any((value <= 0.0) | (value > 1.0)):
        raise ValueError("Ход должен лежать в интервале (0, 1]")
    return 1.0/value-1.0


def radial_signal_time(star, start_radius, end_radius):
    """Время наружного радиального сигнала по удалённым часам."""
    start = float(start_radius)
    end = float(end_radius)
    if start < star.surface_radius or end <= start:
        raise ValueError("Нужны R поверхности <= начальный радиус < конечного")
    gravitational_radius = 2.0*G*star.surface_mass/C**2
    flat_time = (end-start)/C
    delay = gravitational_radius/C*np.log(
        (end-gravitational_radius)/(start-gravitational_radius),
    )
    return flat_time+delay, delay


if __name__ == "__main__":
    material = SlyEquationOfState()
    rho14 = density_for_mass(1.4, material)
    for solver in (solve_tov, solve_phase_rewrite_of_tov):
        star = solver(rho14, material)
        print(
            star.formulation, star.surface_mass/SOLAR_MASS,
            star.surface_radius/1000.0, star.compactness, star.lapse[0],
        )
    rho_max, largest = maximum_mass(material)
    print(
        "максимум", rho_max, largest.surface_mass/SOLAR_MASS,
        largest.surface_radius/1000.0, largest.compactness,
    )
    reference = solve_phase_rewrite_of_tov(rho14, material)
    total, delay = radial_signal_time(
        reference, reference.surface_radius, 100_000.0,
    )
    print("сигнал до 100 км, мкс", total*1e6, "задержка", delay*1e6)
