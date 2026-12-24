"""Проверка выхода сигналов для выбранного действия с общим конусом."""

import argparse
import json

import sympy as s

from .конечный_источник_с_переносом import build_source, evaluate_source
from .полный_символ_наблюдателя import common_cone_conditions, scalar_blocks
from .вакуум_с_переносом_тетта import solve_vacuum, vacuum_clock_and_residual


def check_symbol():
    """Точное согласование семи скоростей и положительность при 0 < ε < 1/2."""
    system, _, kinetic, gradient = scalar_blocks()
    c = system['coeff']
    F, h, eps, amplitude = s.symbols('F h eps R', positive=True)
    chosen = dict(zip(
        (c[name] for name in ('F', 'FR', 'ca', 'As', 'Bs', 'Cs', 'er', 'ek')),
        (F, h, 2*eps*F, -1, -amplitude**2, 0, 0, 0),
    ))
    matching = common_cone_conditions()
    K = kinetic.subs(matching, simultaneous=True).subs(chosen).applyfunc(s.factor)
    G = gradient.subs(matching, simultaneous=True).subs(chosen).applyfunc(s.factor)
    schur = s.factor(K[1, 1] - K[0, 1]**2/K[0, 0])
    identities = (
        K == G,
        K[0, 2] == K[1, 2] == 0,
        K[2, 2] == amplitude**2,
        s.simplify(K[0, 0] - F*(2-eps)/(2*eps)) == 0,
        s.simplify(schur - 1 - 2*(3-2*eps)*h*h/(F*(2-eps))) == 0,
        s.simplify(matching[c['cw']].subs(chosen) - 4*F*(1-eps)) == 0,
    )
    if not all(identities):
        raise ArithmeticError('Согласование полного главного оператора не подтверждено.')


def check_source(epsilon, *, end=75., step=1e-5, slope_bracket=(-4.5, -4.)):
    """Сферические уравнения прежние, поскольку завихрение равно нулю."""
    vacuum = solve_vacuum(eps=epsilon, end=end, step=step, slope_bracket=slope_bracket)
    if not vacuum['outside'].success or vacuum['outside'].t[-1] != end or not vacuum['inside'].success:
        raise RuntimeError('Вакуумное решение не достигло границ расчёта.')
    source = build_source(vacuum)
    grids = [evaluate_source(source, points) for points in (4000, 8000)]
    inside, outside = [vacuum_clock_and_residual(vacuum, radius) for radius in (.99, 1.01)]
    if not (inside['outgoing'] < 0 < outside['outgoing']
            and min(vacuum['energy'], grids[-1]['min_u']) > 0):
        raise RuntimeError('Признаки причинного запирания при конечной энергии не подтверждены.')
    return dict(epsilon=epsilon, energy=vacuum['energy'], N_boundary=vacuum['N_h'],
                L_boundary=vacuum['L_h'], slope=vacuum['j'], charge=grids[-1]['charge'],
                min_spatial_inverse=grids[-1]['min_u'],
                outgoing=[inside['outgoing'], outside['outgoing']],
                stationary_clock_squared=[inside['stationary_clock_squared'],
                                          outside['stationary_clock_squared']],
                direction_residual=[inside['direction_residual'], outside['direction_residual']],
                constraints=[[grid['max_h'], grid['max_hr']] for grid in grids])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('epsilon', nargs='*', type=float)
    parser.add_argument('--end', type=float, default=75.)
    parser.add_argument('--step', type=float, default=1e-5)
    parser.add_argument('--bracket', nargs=2, type=float, default=(-4.5, -4.))
    args = parser.parse_args()
    check_symbol()
    for epsilon in args.epsilon:
        result = check_source(epsilon, end=args.end, step=args.step, slope_bracket=args.bracket)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
