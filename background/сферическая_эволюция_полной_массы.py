"""Совместная эволюция Ψ и скалярной связи Θ из одного гамильтониана.

Радиальное приближение: гамма=c=mu=1. На внешней границе поток Ψ нулевой;
аналитическая энергия вакуумного хвоста Θ включена в функционал.
"""

from dataclasses import dataclass
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded


@dataclass
class RadialHamiltonian:
    cells: int = 256
    outer_radius: float = 80.

    def __post_init__(self):
        self.step = self.outer_radius/self.cells
        faces = np.arange(self.cells+1)*self.step
        self.radius = (np.arange(self.cells)+.5)*self.step
        self.volume = 4*np.pi*np.diff(faces**3)/3
        self.edges = 4*np.pi*faces[1:-1]**2/self.step
        self.boundary = 16*np.pi*self.radius[-1]

    def unpack(self, state):
        return state.reshape(2, 2, self.cells)

    def constraint(self, psi, momentum):
        """Минимизировать по v при фиксированных канонических Ψ,π."""
        gradient_square = np.sum(np.diff(psi, axis=1)**2, axis=0)
        source = self.volume*np.sum(momentum**2+psi**2, axis=0)
        gradient_source = .5*self.edges*gradient_square
        source[:-1] += gradient_source
        source[1:] += gradient_source
        diagonal = source.copy()
        diagonal[:-1] += 4*self.edges
        diagonal[1:] += 4*self.edges
        diagonal[-1] += self.boundary
        bands = np.zeros((3, self.cells))
        bands[1] = diagonal
        bands[0, 1:] = -4*self.edges
        bands[2, :-1] = -4*self.edges
        right = np.zeros(self.cells)
        right[-1] = self.boundary
        root_rate = solve_banded((1, 1), bands, right)
        return root_rate, source

    def energy_and_mass(self, state):
        psi, momentum = self.unpack(state)
        v, source = self.constraint(psi, momentum)
        energy = (
            .5*np.dot(source, v*v)
            +2*np.dot(self.edges, np.diff(v)**2)
            +.5*self.boundary*(1-v[-1])**2
        )
        far_energy = .5*self.boundary*(1-v[-1])
        return float(energy), float(far_energy)

    def charge(self, state):
        psi, momentum = self.unpack(state)
        return float(np.dot(
            self.volume, psi[0]*momentum[1]-psi[1]*momentum[0]
        ))

    def rhs(self, time, state):
        psi, momentum = self.unpack(state)
        v, _ = self.constraint(psi, momentum)
        rate = v*v
        psi_dot = rate*momentum
        weighted_gradient = (
            .5*self.edges*(rate[1:]+rate[:-1])*np.diff(psi, axis=1)
        )
        divergence = np.zeros_like(psi)
        divergence[:, :-1] += weighted_gradient
        divergence[:, 1:] -= weighted_gradient
        momentum_dot = divergence/self.volume-rate*psi
        return np.array([psi_dot, momentum_dot]).ravel()

    def initial_bound_state(self, bound_state, inward_phase=0.):
        """Перенести стационарное решение и при необходимости задать поток."""
        phi, _, v, _ = bound_state.solution.sol(self.radius)
        omega = bound_state.solution.p[0]
        # Гладкая фаза с нулевым градиентом в центре.
        phase = inward_phase*self.radius**2/20
        psi = np.array([phi*np.cos(phase), phi*np.sin(phase)])
        momentum = omega/v**2*np.array([-psi[1], psi[0]])
        return np.array([psi, momentum]).ravel()

    def charge_radius(self, state, fraction=.9):
        psi, momentum = self.unpack(state)
        density = self.volume*(psi[0]*momentum[1]-psi[1]*momentum[0])
        if density.min() < -1e-6*abs(density).max():
            raise ValueError("Заряд меняет знак; радиус доли не определён")
        cumulative = np.cumsum(density)
        target = fraction*cumulative[-1]
        cell = int(np.searchsorted(cumulative, target))
        before = cumulative[cell-1] if cell else 0.
        share = (target-before)/density[cell]
        inner, outer = cell*self.step, (cell+1)*self.step
        return float((inner**3+share*(outer**3-inner**3))**(1/3))

    def evolve(self, state, end=10., relative_tolerance=1e-9):
        return solve_ivp(
            self.rhs, (0, end), state, method="DOP853",
            rtol=relative_tolerance, atol=relative_tolerance*1e-3,
            max_step=self.step/4,
        )


def main():
    from background.скалярная_ветвь_с_полной_массой import solve_bound_state

    bound = solve_bound_state(.1)
    for cells in (128, 256, 512):
        model = RadialHamiltonian(cells)
        initial = model.initial_bound_state(bound, inward_phase=.03)
        evolution = model.evolve(initial, end=8.)
        if not evolution.success:
            raise RuntimeError(evolution.message)
        final = evolution.y[:, -1]
        energy0, _ = model.energy_and_mass(initial)
        energy1, far_energy = model.energy_and_mass(final)
        charge0 = model.charge(initial)
        charge1 = model.charge(final)
        psi, momentum = model.unpack(final)
        v, _ = model.constraint(psi, momentum)
        print(json.dumps({
            "cells": cells, "end_time": 8., "initial_energy": energy0,
            "relative_energy_change": energy1/energy0-1,
            "relative_charge_change": charge1/charge0-1,
            "relative_mass_gap": far_energy/energy1-1,
            "initial_charge_radius_90": model.charge_radius(initial),
            "final_charge_radius_90": model.charge_radius(final),
            "final_central_rate": float(v[0]**2),
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
