"""Два локализованных возмущения Ψ в стационарной внешней области источника."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
from scipy.special import ive

from .конечный_источник_тетта import vacuum_charge
from .сравнение_источников_равной_массы import EPSILON


def exterior_grid(solution, location, spacing, half_span, *, schwarzschild=False):
    """Однородная сетка по x, dx=L dr/N. Четвёртая переменная — ∫L dr."""
    half = int(np.ceil(half_span/spacing))
    x = np.arange(-half+1, half)*spacing
    if solution is None:
        return x+location, x, np.ones_like(x), np.zeros_like(x)
    edge = solution.x[-1]
    nu, a = solution.y[:2, -1]
    mass, nuinf = vacuum_charge(edge, nu, a, EPSILON)
    epsilon = 0. if schwarzschild else EPSILON
    b_edge, nu_edge = edge*a, nu-nuinf
    if schwarzschild:
        b_edge = mass/(edge-2*mass)
        nu_edge = 0.5*np.log1p(-2*mass/edge)

    def denominator(b):
        return 1+2*b+epsilon*b*b/2

    def propagate(rhs, interval, initial, points):
        result = solve_ivp(rhs, interval, initial, t_eval=points, method='DOP853',
                           rtol=2e-12, atol=2e-15)
        if not result.success:
            raise RuntimeError(result.message)
        return result.y

    def radial(r, state):
        b, _ = state
        return [-b*denominator(b)/r, b/r]

    b, nu = propagate(radial, (edge, location), (b_edge, nu_edge), [location])[:, 0]
    initial = (location, b, nu, 0.)

    def optical(_, state):
        r, b, nu, _ = state
        lapse = np.exp(nu)
        speed = lapse/np.sqrt(denominator(b))
        return [speed, -speed*b*denominator(b)/r, speed*b/r, lapse]

    right = x[half-1:]
    left = propagate(optical, (0, -right[-1]), initial, -right)
    upper = propagate(optical, (0, right[-1]), initial, right)
    r, b, nu, distance = np.hstack((left[:, :0:-1], upper))
    if r[0] <= edge:
        raise ValueError('Левая граница попала внутрь области исходной краевой задачи.')
    lapse = np.exp(nu)
    # r_xx/r = (N/L)² (ν′−λ′)/r, отсюда остаётся один вакуумный коэффициент.
    curvature = lapse**2/denominator(b) * b*(2+epsilon*b/2)/r**2
    return r, distance, lapse, curvature


def kinetic(values, spacing):
    """−∂²/∂x² четвёртого порядка, нули на концах, нечётное продолжение."""
    second = 2*values
    second[:, 1:] -= values[:, :-1]
    second[:, :-1] -= values[:, 1:]
    correction = 2*second
    correction[:, 1:] -= second[:, :-1]
    correction[:, :-1] -= second[:, 1:]
    return (second + correction/12) / spacing**2


def spectral_batch(grid, spacing, width, orders, rank):
    """Разложение свободного отсчёта в центре пакета по степеням оператора H−1."""
    r, distance, lapse, curvature = grid
    center = len(r)//2
    location = r[center]
    angular = orders[:, None]
    kappa = r*location/width**2
    radial = (r/location)*np.exp(-0.5*(distance/width)**2)
    initial = ((2*angular+1)*np.sqrt(np.pi/(2*kappa))
               * ive(angular+0.5, kappa)*radial)
    norm = np.linalg.norm(initial, axis=1)
    basis = initial/norm[:, None]
    potential = lapse**2-1+curvature + lapse**2*angular*(angular+1)/r**2
    diagonal = np.empty((len(orders), rank))
    offdiag = np.empty((len(orders), rank-1))
    probe = np.empty_like(diagonal)
    previous = np.zeros_like(basis)
    for j in range(rank):
        probe[:, j] = basis[:, center]*norm
        product = kinetic(basis, spacing) + potential*basis
        diagonal[:, j] = np.sum(basis*product, axis=1)
        if j+1 < rank:
            product -= diagonal[:, j, None]*basis + previous
            offdiag[:, j] = np.linalg.norm(product, axis=1)
            previous = offdiag[:, j, None]*basis
            basis = product/offdiag[:, j, None]
    frequencies, coefficients = [], []
    for d, b, readout in zip(diagonal, offdiag, probe):
        eigenvalues, vectors = eigh_tridiagonal(d, b)
        frequencies.extend(np.sqrt(1+eigenvalues))
        coefficients.extend((readout @ vectors)*vectors[0])
    return frequencies, coefficients


def packet_spectrum(grid, spacing, width, rank=32, angular_cutoff=7.):
    location = grid[0][len(grid[0])//2]
    count = int(np.ceil(angular_cutoff*location/width))+1
    frequencies, coefficients = [], []
    for start in range(0, count, 32):
        orders = np.arange(start, min(start+32, count))
        w, c = spectral_batch(grid, spacing, width, orders, rank)
        frequencies.extend(w)
        coefficients.extend(c)
    return np.asarray(frequencies), np.asarray(coefficients)


def peak_clock(spectrum, tick):
    """Время положительного максимума Re Ψ при начальной нулевой скорости."""
    w, c = spectrum
    weighted = c*w
    offsets = w-1
    end = (tick+0.5)*2*np.pi
    # Если эта оценка положительна, огибающая производной не обращается
    # в ноль и её фаза не может пропустить или добавить один максимум.
    slope = np.sum(abs(weighted*offsets))
    lower = np.sum(weighted) - end*slope
    if lower <= slope:
        raise ValueError('Для данного интервала единственность отсчёта не подтверждена.')
    def phase(t):
        envelope = np.sum(weighted*np.exp(-1j*offsets*t))
        return t - np.angle(envelope) - 2*np.pi*tick
    center = 2*np.pi*tick
    return brentq(phase, center-np.pi, center+np.pi, xtol=3e-12)


def compare(near, far, ticks=1000):
    end = peak_clock(far, ticks)
    # Определяем число целых циклов у ближнего пакета, включая плоскую проверку.
    center = peak_clock(near, ticks)
    lower = ticks-1 if end < center else ticks
    left, right = peak_clock(near, lower), peak_clock(near, lower+1)
    if not left <= end <= right:
        raise ValueError('Разность показаний вышла за интервал соседних максимумов.')
    count = lower + (end-left)/(right-left)
    return count, end, np.sum(near[1]*np.cos(near[0]*center))


def main():
    from .конечный_источник_тетта import solve, summary
    from .сравнение_источников_равной_массы import XI

    solution = solve(.4, XI, EPSILON, 140., 2e-8, inner=.00025)
    if not solution.success:
        raise RuntimeError(solution.message)
    print('Масса источника', summary(solution, XI, EPSILON)['aL'])
    radii = (8000., 16000.)
    widths = (300., 400.)
    for spacing, rank, cutoff in [(14.,16,6.5), (10.,28,7.), (7.,40,8.)]:
        for name, source, gr in [('Θ–Ψ', solution, False), ('ОТО', solution, True),
                                 ('Без источника', None, False)]:
            spectra = {}
            for radius in radii:
                grid = exterior_grid(source, radius, spacing, 6600., schwarzschild=gr)
                for width in widths:
                    spectra[radius, width] = packet_spectrum(grid, spacing, width, rank, cutoff)
            for w1 in widths:
                for w2 in widths:
                    count, end, amplitude = compare(spectra[radii[0], w1], spectra[radii[1], w2])
                    print(f'{name}, шаг {spacing}, ширины {w1:g}/{w2:g}: '
                          f'{count:.10f} цикла, T={end:.8f}, амплитуда={amplitude:.8f}',
                          flush=True)


if __name__ == '__main__':
    main()
