"""Свободный интервал между максимумами после двух разных одиночных толчков."""

from .конечный_источник_тетта import solve
from .период_свободной_пульсации import free_periods
from .спектр_связанных_источников import assemble
from .сравнение_источников_равной_массы import XI, EPSILON


def test_peak_period_is_recovered_without_periodic_forcing():
    solution = solve(.4, XI, EPSILON, 140., 2e-8, inner=.00025)
    assert solution.success
    system = assemble(solution, 80., 50)
    for width, push in [(1., 130.), (1.5, 260.)]:
        periods, drift = free_periods(solution, system, .4, width, push, 1., 4)
        assert len(periods) >= 9
        assert abs(periods.mean()-215.15) < .3
        assert drift < 1e-8
