"""Численная эволюция шести полей из единственного сферического действия.

Безразмерные коэффициенты действия равны единице. Расчёт короткого времени
на расширенной области: внешняя граница отражающая, не поглощающая.
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from сферическая_динамика import equations
from связанный_тензорный_профиль import Profile


@lru_cache(maxsize=1)
def compiled():
    e = equations()
    state_symbols = set([e['r'], *e['q'], *e['v'], *e['g'],
                         *e['acc'], *e['mixed'], *e['second']])
    parameters = {x: 1 for x in e['lagrangian'].free_symbols-state_symbols}
    rest = e['residual'].subs(dict.fromkeys(e['acc'], 0)).subs(parameters)
    inverse = e['s']/e['r']**2*e['weights'].subs(parameters).inv()
    acceleration = -inverse*rest
    args = [e['r'], *e['q'], *e['v'], *e['g'], *e['mixed'], *e['second']]
    rhs = sp.lambdify(args, list(acceleration), 'numpy', cse=True)
    observables = sp.lambdify(
        [e['r'], *e['q'], *e['v'], *e['g']],
        [e[name].subs(parameters) for name in
         ('energy', 'charge', 'energy_flux', 'charge_flux')], 'numpy', cse=True)
    rates = sp.lambdify(
        [e['r'], *e['q'], *e['v'], *e['g'], *e['acc'], *e['mixed']],
        [e['time'](e[name]).subs(parameters) for name in ('energy', 'charge')],
        'numpy', cse=True)
    return rhs, observables, rates


def derivatives(fields, spacing):
    # Центр вне узлов. u,a,b,p,z чётные, h нечётная.
    parity = np.array([1, 1, 1, -1, 1, 1])[:, None]
    left = fields[:, :1]*parity
    right = -fields[:, -1:]
    extended = np.concatenate((left, fields, right), axis=1)
    first = (extended[:, 2:]-extended[:, :-2])/(2*spacing)
    second = (extended[:, 2:]-2*fields+extended[:, :-2])/spacing**2
    return first, second


def initial(radius, amplitude=.2, phase_curvature=.1):
    q = np.zeros((6, len(radius)))
    v = np.zeros_like(q)
    envelope = amplitude*np.maximum(1-(radius/4)**2, 0)**4
    phase = phase_curvature*radius**2/2
    q[4], q[5] = envelope*np.cos(phase), envelope*np.sin(phase)
    v[4], v[5] = -q[5], q[4]
    return np.stack((q, v))


def profile_initial(radius, data, scale=1.):
    """Стационарный вариационный профиль в переменных эволюции L_loc."""
    if data.get('zeta') != 0:
        raise ValueError('Для эволюции L_loc нужен профиль с zeta=0')
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Масштаб профиля должен быть положительным')
    model = Profile(data['charge'], data['basis'], 16,
                    data['width_min'], data['width_max'], 0.)
    coefficients = np.asarray(data['coefficients']).reshape(4, data['basis'])
    y = radius[:, None]/(model.length*scale)
    base = np.exp(-y*y/(2*model.widths[None, :]**2))
    R = model.rscale*(base@coefficients[0])
    u = model.height*(base@coefficients[1])
    a = model.xscale*(base@coefficients[2])
    b = model.xscale*((y*y*base)@coefficients[3])
    q = np.vstack((u, a, b, np.zeros_like(R), R, np.zeros_like(R)))
    v = np.zeros_like(q)
    # I масштабируется как scale³, поэтому это сохраняет исходный полный Q.
    v[5] = data['omega']*R/scale**3
    return np.stack((q, v))


def evolve(cells=80, end=1., outer=12., amplitude=.2, phase_curvature=.1,
           samples=21, step_divisor=8, initializer=None):
    if (cells < 16 or end <= 0 or outer <= 4 or amplitude <= 0
            or samples < 2 or step_divisor < 1
            or not np.isfinite([end, outer, amplitude, phase_curvature, step_divisor]).all()):
        raise ValueError('Нужны конечные параметры, не менее 16 ячеек, '
                         'положительные время и амплитуда, радиус >4')
    spacing = outer/cells
    radius = (np.arange(cells)+.5)*spacing
    acceleration, observe, rates = compiled()

    def rhs(time, flat):
        q, v = flat.reshape(2, 6, cells)
        gradient, second = derivatives(q, spacing)
        mixed, _ = derivatives(v, spacing)
        force = np.asarray(acceleration(radius, *q, *v, *gradient, *mixed, *second))
        return np.stack((v, force)).ravel()

    start = (initial(radius, amplitude, phase_curvature) if initializer is None
             else np.asarray(initializer(radius), dtype=float))
    if start.shape != (2, 6, cells) or not np.isfinite(start).all():
        raise ValueError('Начальное состояние должно иметь форму (2,6,cells)')
    solution = solve_ivp(rhs, (0, end), start.ravel(), method='DOP853',
                         rtol=2e-9, atol=2e-11, max_step=spacing/step_divisor,
                         t_eval=np.linspace(0, end, samples))
    if not solution.success or not np.isfinite(solution.y).all():
        raise RuntimeError(solution.message)
    history = []
    for time, flat in zip(solution.t, solution.y.T):
        q, v = flat.reshape(2, 6, cells)
        gradient, second = derivatives(q, spacing)
        mixed, _ = derivatives(v, spacing)
        energy, charge, energy_flux, charge_flux = observe(radius, *q, *v, *gradient)
        force = acceleration(radius, *q, *v, *gradient, *mixed, *second)
        energy_rate, charge_rate = rates(radius, *q, *v, *gradient, *force, *mixed)
        def local_error(rate, flux, density):
            extended = np.concatenate((-flux[:1], flux, -flux[-1:]))
            divergence = (extended[2:]-extended[:-2])/(2*spacing)
            return float(np.sum(np.abs(rate+divergence))/np.sum(np.abs(density)))
        s = np.exp(-q[0])
        dr = np.exp(2*(q[1]+q[2]))
        root = np.sqrt(q[3]**2+dr)
        # Рационализация исключает вычитание близких чисел при h>0.
        speed = s*dr/(root+q[3])
        norm = np.sum(np.abs(charge))
        history.append(dict(t=float(time), energy=float(4*np.pi*spacing*np.sum(energy)),
                            charge=float(4*np.pi*spacing*np.sum(charge)),
                            charge_radius=float(np.sqrt(np.sum(radius**2*np.abs(charge))/norm)),
                            s_min=float(s.min()), outgoing_min=float(speed.min()),
                            max_front_speed=float(np.max(s*(root+np.abs(q[3])))),
                            negative_charge_fraction=float(np.sum(np.maximum(-charge, 0))/norm),
                            field_increment_max=float(np.max(np.abs(np.diff(q, axis=1)))),
                            central_b_over_r2=float(q[2, 0]/radius[0]**2),
                            tensor_max=[float(np.max(np.abs(row))) for row in q[:4]],
                            local_energy_error=local_error(energy_rate, energy_flux, energy),
                            local_charge_error=local_error(charge_rate, charge_flux, charge),
                            outer_flux_max=float(max(abs(energy_flux[-1]), abs(charge_flux[-1])))))
    energy0, charge0 = history[0]['energy'], history[0]['charge']
    return dict(cells=cells, spacing=spacing, end=end, outer=outer,
                amplitude=amplitude, phase_curvature=phase_curvature,
                samples=samples, step_divisor=step_divisor,
                coefficients='Все коэффициенты L_loc равны 1; безразмерная постановка',
                boundary='Нулевая отражающая граница; её влияние проверяется увеличением области',
                max_energy_error=max(abs(x['energy']/energy0-1) for x in history),
                max_charge_error=max(abs(x['charge']/charge0-1) for x in history),
                history=history), solution.y[:, -1].reshape(2, 6, cells)


def summarize(report):
    """Минимумы только по сохранённым моментам; достоверность требует сравнения сеток."""
    history = report['history']
    minimum = min(history, key=lambda row: row['s_min'])
    summary = {key: value for key, value in report.items() if key != 'history'}
    summary.update(initial_energy=history[0]['energy'],
                   initial_s_min=history[0]['s_min'],
                   initial_radius=history[0]['charge_radius'],
                   sampled_s_min=minimum['s_min'], sampled_minimum_time=minimum['t'],
                   final_s_min=history[-1]['s_min'],
                   sampled_radius_min=min(row['charge_radius'] for row in history),
                   final_radius=history[-1]['charge_radius'],
                   final_central_b_over_r2=history[-1]['central_b_over_r2'])
    for name in ('local_energy_error', 'local_charge_error', 'negative_charge_fraction',
                 'outer_flux_max', 'field_increment_max', 'max_front_speed'):
        summary['max_'+name] = max(row[name] for row in history)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cells', type=int, nargs='+', default=[80, 160, 320])
    parser.add_argument('--end', type=float, default=1.)
    parser.add_argument('--amplitude', type=float, default=.2)
    parser.add_argument('--phase-curvature', type=float, default=.1)
    parser.add_argument('--outer', type=float, default=12.)
    parser.add_argument('--samples', type=int, default=21)
    parser.add_argument('--step-divisor', type=float, default=8)
    parser.add_argument('--summary', action='store_true', help='Краткие показатели для сравнения сеток')
    parser.add_argument('--profile', help='JSON стационарного профиля L_loc с zeta=0')
    parser.add_argument('--profile-scale', type=float, default=1.,
                        help='Равномерно изменить размер профиля, сохраняя Q')
    args = parser.parse_args()
    data = json.loads(Path(args.profile).read_text()) if args.profile else None
    initializer = (lambda radius: profile_initial(radius, data, args.profile_scale)) if data else None
    results = []
    for cells in args.cells:
        report, _ = evolve(cells, args.end, args.outer, args.amplitude,
                           args.phase_curvature, args.samples, args.step_divisor,
                           initializer)
        results.append(summarize(report) if args.summary else report)
    print(json.dumps(results, ensure_ascii=False, indent=2))
