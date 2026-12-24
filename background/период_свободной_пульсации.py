"""Период по последовательным максимумам амплитуды в центре источника."""

import numpy as np
from scipy.signal import find_peaks

from .конечный_источник_тетта import solve, summary
from .сравнение_источников_равной_массы import EPSILON, XI
from .спектр_связанных_источников import assemble
from .свободный_фазовый_отклик import free_signal


def free_periods(solution, system, zc, width, push, dt, degree):
    """Времена пиков без частотного фильтра и отбора по ожидаемому периоду."""
    times, record, drift = free_signal(solution, system, zc, 0., width, dt, degree,
                                       duration=2400., pulse_duration=push)
    carrier = summary(solution, XI, EPSILON)['omega']
    amplitude = (record * np.exp(1j*carrier*times)).real
    indices = find_peaks(amplitude)[0]
    # Вершина параболы через три соседние выборки уменьшает ошибку отсчёта.
    left, middle, right = amplitude[indices-1], amplitude[indices], amplitude[indices+1]
    offsets = 0.5 * (left-right) / (left-2*middle+right)
    peaks = times[indices] + offsets*times[1]
    return np.diff(peaks), drift


def main():
    previous = None
    for zc in (0.3, 0.4):
        solution = solve(zc, XI, EPSILON, 140., 2e-8, previous, .00025)
        if not solution.success:
            raise RuntimeError(solution.message)
        previous = solution
        for boundary, elements, dt in [(80., 50, 1.), (135., 85, .5)]:
            system = assemble(solution, boundary, elements)
            for width, push in [(1., 130.), (2., 170.), (1.5, 260.)]:
                periods, drift = free_periods(solution, system, zc, width, push, dt, 4)
                print(zc, boundary, width, push, len(periods), periods.mean(),
                      periods.min(), periods.max(), drift, flush=True)


if __name__ == '__main__':
    main()
