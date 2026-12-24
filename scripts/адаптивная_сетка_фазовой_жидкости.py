"""Перестраиваемая сетка для совместной фазовой жидкости Θ–Ψ."""

from __future__ import annotations

import numpy as np

from совместная_фазовая_жидкость import conservative_step


def limited_measure_slopes(measure_edges, values, positive=False):
    """Ограниченные наклоны плотности в координате меры."""
    centers = 0.5*(measure_edges[:-1]+measure_edges[1:])
    slopes = np.zeros_like(values)
    left = (values[1:-1]-values[:-2])/(centers[1:-1]-centers[:-2])
    right = (values[2:]-values[1:-1])/(centers[2:]-centers[1:-1])
    same = left*right > 0.0
    slopes[1:-1] = np.where(
        same,
        np.sign(left)*np.minimum(np.abs(left), np.abs(right)),
        0.0,
    )
    if positive:
        widths = np.diff(measure_edges)
        bound = np.divide(
            2*np.maximum(values, 0.0), widths,
            out=np.zeros_like(values), where=widths > 0.0,
        )
        slopes = np.clip(slopes, -bound, bound)
    return slopes


def cumulative_piecewise(
    edges, values, points, radial_power, positive=False,
):
    """Интеграл ограниченного линейного профиля до заданных точек."""
    measure_edges = edges**(radial_power+1)/(radial_power+1)
    shell = values*np.diff(measure_edges)
    cumulative = np.concatenate(([0.0], np.cumsum(shell)))
    slopes = limited_measure_slopes(measure_edges, values, positive)
    centers = 0.5*(measure_edges[:-1]+measure_edges[1:])
    indices = np.searchsorted(edges, points, side="right")-1
    indices = np.clip(indices, 0, len(values)-1)
    measure_points = points**(radial_power+1)/(radial_power+1)
    start = measure_edges[indices]
    offset = measure_points-start
    correction = 0.5*slopes[indices]*(
        (measure_points-centers[indices])**2
        -(start-centers[indices])**2
    )
    return cumulative[indices]+values[indices]*offset+correction


def remap_density(
    old_edges, old_values, new_edges, radial_power, positive=False,
):
    """Консервативно перенести плотность между радиальными сетками."""
    cumulative = cumulative_piecewise(
        old_edges, old_values, new_edges, radial_power, positive,
    )
    measure = new_edges**(radial_power+1)/(radial_power+1)
    return np.diff(cumulative)/np.diff(measure)


def particle_adapted_radius(
    model, state, followed_fraction=0.9995, strength=0.1,
):
    """Расставить внутренние узлы по равным долям числа частиц."""
    if not 0.9 < followed_fraction < 1.0:
        raise ValueError("Доля вещества должна лежать между 0.9 и 1")
    if not 0.0 < strength <= 1.0:
        raise ValueError("Доля перестройки должна лежать между 0 и 1")
    conserved, _ = model.unpack(state)
    edges, volumes = model.cell_geometry()
    shell = volumes*np.maximum(conserved, 0.0)
    cumulative = np.concatenate(([0.0], np.cumsum(shell)))
    total = cumulative[-1]
    interior_count = max(8, int(0.82*model.cells))
    targets = np.linspace(0.0, followed_fraction*total, interior_count)
    interior = np.interp(targets, cumulative, edges)
    join = interior[-1]
    exterior = np.linspace(
        join, model.outer, model.cells-interior_count+1,
    )[1:]
    target_radius = np.concatenate((interior, exterior))
    radius = (1.0-strength)*model.radius+strength*target_radius
    if np.any(np.diff(radius) <= 0.0):
        raise FloatingPointError("Адаптивная сетка потеряла порядок узлов")
    return radius


def remap_state(model, state, new_radius):
    """Сохранить число частиц и разность фазы при перестройке сетки."""
    old_edges, _ = model.cell_geometry()
    conserved, gradient = model.unpack(state)
    old_radius = model.radius.copy()
    model.radius = np.asarray(new_radius, dtype=float)
    model.dr = float(np.min(np.diff(model.radius)))
    new_edges, _ = model.cell_geometry()
    moved_conserved = remap_density(
        old_edges, conserved, new_edges, radial_power=2, positive=True,
    )
    moved_gradient = remap_density(
        old_edges, gradient, new_edges, radial_power=0,
    )
    if not np.all(np.isfinite(moved_conserved+moved_gradient)):
        model.radius = old_radius
        raise FloatingPointError("Перенос на адаптивную сетку потерял конечность")
    return np.vstack((moved_conserved, moved_gradient)).ravel()


def adapt(model, state, followed_fraction=0.9995, strength=0.1):
    new_radius = particle_adapted_radius(
        model, state, followed_fraction, strength,
    )
    return remap_state(model, state, new_radius)


def evolve_adaptive(
    model,
    state,
    end=6.0,
    samples=13,
    courant=0.14,
    regrid_interval=0.6,
    followed_fraction=0.9995,
    adaptation_strength=0.6,
):
    """Эволюция с периодической консервативной перестройкой сетки."""
    if min(end, courant, regrid_interval) <= 0.0 or samples < 2:
        raise ValueError("Неверны параметры эволюции")
    initial = model.observe(state)
    times = np.linspace(0.0, end, samples)
    current = np.array(state, copy=True)
    time = 0.0
    next_regrid = regrid_interval
    history = []
    failure = None
    for target in times:
        while time < target-1e-14:
            spacing = float(np.min(np.diff(model.radius)))
            step = min(courant*spacing, target-time, next_regrid-time)
            try:
                current = conservative_step(model, current, time, step)
            except FloatingPointError as error:
                failure = str(error)
                break
            time += step
            if time >= next_regrid-1e-13:
                try:
                    current = adapt(
                        model, current, followed_fraction, adaptation_strength,
                    )
                except FloatingPointError as error:
                    failure = str(error)
                    break
                next_regrid += regrid_interval
        row = model.observe(current)
        row["time"] = float(time if failure else target)
        row["minimum_spacing"] = float(np.min(np.diff(model.radius)))
        history.append(row)
        if failure:
            break
    return {
        "initial": initial,
        "final": history[-1],
        "history": history,
        "state": current,
        "complete": failure is None,
        "failure": failure,
        "particle_error": max(
            abs(row["particle_number"]/initial["particle_number"]-1)
            for row in history
        ),
        "mass_error": max(
            abs(row["mass"]/initial["mass"]-1) for row in history
        ),
    }


if __name__ == "__main__":
    from совместная_фазовая_жидкость import CoupledPhaseFluid

    fluid = CoupledPhaseFluid(cells=120)
    initial, _ = fluid.moving_state(central_potential=2.0, peak_velocity=0.08)
    result = evolve_adaptive(fluid, initial, end=1.0, samples=3)
    print(result["final"])
    print(result["particle_error"], result["mass_error"])
