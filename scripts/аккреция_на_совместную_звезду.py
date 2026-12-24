"""Аккреция фазового слоя Ψ на стационарную совместную звезду."""

from __future__ import annotations

import numpy as np

from совместный_сферический_коллапс import evolve_state
from стационарная_звезда_в_совместной_динамике import (
    stationary_dynamic_state,
)


def add_ingoing_shell(
    model,
    star_state,
    amplitude=0.012,
    center=16.0,
    width=1.2,
    phase_wave=0.8,
):
    if min(amplitude, center, width, phase_wave) <= 0:
        raise ValueError("Параметры слоя должны быть положительными")
    if center-4*width <= 0 or center+4*width >= model.outer:
        raise ValueError("Слой должен быть отделён от центра и внешнего края")
    radius = model.radius
    envelope = amplitude*np.exp(-((radius-center)/width)**2)
    shell_1 = envelope*np.cos(phase_wave*radius)
    shell_2 = -envelope*np.sin(phase_wave*radius)
    gradient_1 = model.derivative(shell_1)
    gradient_2 = model.derivative(shell_2)
    momentum_1 = gradient_1.copy()
    momentum_2 = gradient_2.copy()
    nonzero = radius > 0
    momentum_1[nonzero] += shell_1[nonzero]/radius[nonzero]
    momentum_2[nonzero] += shell_2[nonzero]/radius[nonzero]
    shell = np.vstack((shell_1, momentum_1, shell_2, momentum_2))
    shell[:, 0] = 0.0
    shell[:, -1] = 0.0
    return star_state+shell.ravel()


def prepare_accretion(
    star_amplitude=0.08,
    shell_amplitude=0.012,
    cells=320,
    outer=24.0,
):
    model, star, stationary = stationary_dynamic_state(
        central_amplitude=star_amplitude,
        cells=cells,
        outer=outer,
        outer_isotropic=35.0,
    )
    combined = add_ingoing_shell(
        model, star, amplitude=shell_amplitude,
    )
    star_data = model.observe(star)
    combined_data = model.observe(combined)
    return model, combined, {
        "stationary": stationary,
        "star": star_data,
        "combined": combined_data,
        "added_mass": combined_data["mass"]-star_data["mass"],
        "added_charge": combined_data["charge"]-star_data["charge"],
    }


def evolve_accretion(
    star_amplitude=0.08,
    shell_amplitude=0.012,
    cells=320,
    outer=24.0,
    end=20.0,
    samples=21,
    rtol=3e-6,
):
    model, initial, preparation = prepare_accretion(
        star_amplitude=star_amplitude,
        shell_amplitude=shell_amplitude,
        cells=cells,
        outer=outer,
    )
    result = evolve_state(
        model, initial, end=end, samples=samples, rtol=rtol,
    )
    result["preparation"] = preparation
    return result


if __name__ == "__main__":
    result = evolve_accretion()
    print("Подготовка:", {
        key: value for key, value in result["preparation"].items()
        if key not in ("star", "combined", "stationary")
    })
    print("Начало:", result["initial"])
    print("Конец:", result["final"])
    print("Ошибки:", result["mass_error"], result["charge_error"])
