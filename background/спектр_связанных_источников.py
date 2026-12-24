"""Слабая форма линейных сферических уравнений и поиск конечных частот."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BarycentricInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigs, splu, LinearOperator

from .совместные_радиальные_возмущения import hessians


def assemble(solution, boundary, elements, degree=4):
    """Локальные многочлены; δln L без пространственной производной.

    Для δln L используем разрывные многочлены степени p−1, согласованные
    со степенью градиента δln N. Остальные четыре переменные непрерывны.
    """
    points, weights = leggauss(degree + 3)
    if boundary > solution.x[-1]:
        raise ValueError('Внешняя граница выходит за область исходного решения.')
    nodes = -np.cos(np.linspace(0, np.pi, degree + 1))
    interpolation = BarycentricInterpolator(nodes, np.eye(degree + 1))
    shapes = interpolation(points)
    derivatives = interpolation.derivative(points)
    interior = leggauss(degree)[0]
    local_shapes = BarycentricInterpolator(interior, np.eye(degree))(points)
    # Меньшие элементы в ядре, большие в убывающем хвосте.
    edges = 6 * np.sinh(np.linspace(0, np.arcsinh(boundary/6), elements + 1))
    half = np.diff(edges) / 2
    radii = edges[:-1, None] + (1 + points) * half[:, None]
    h = hessians(solution, radii.ravel()).reshape(elements, len(points), 15, 15)
    count = elements * degree + 1
    dimension = 4 * count + elements * degree
    positions, blocks = [], [[], [], []]
    for e in range(elements):
        ids = e * degree + np.arange(degree + 1)
        radial_ids = 4*count + e*degree + np.arange(degree)
        indices = np.r_[ids, radial_ids, count + ids, 2*count + ids, 3*count + ids]
        positions.append(indices)
        size = len(indices)
        space = np.zeros((len(points), 15, size))
        time = np.zeros_like(space)
        start = 0
        for j in range(5):
            values = local_shapes if j == 1 else shapes
            part = slice(start, start + values.shape[1])
            space[:, j, part] = values
            if j != 1:
                space[:, j + 5, part] = derivatives / half[e]
            time[:, j + 10, part] = values
            start = part.stop
        weighted = h[e] * (half[e] * weights)[:, None, None]
        for bucket, (left, right) in zip(blocks, ((space, space), (space, time), (time, time))):
            bucket.append((left.transpose(0, 2, 1) @ weighted @ right).sum(axis=0))
    positions = np.array(positions)
    rows = np.repeat(positions, positions.shape[1], axis=1).ravel()
    cols = np.tile(positions, (1, positions.shape[1])).ravel()
    # β(0)=0, на внешней границе фиксируем нормировку, перенос и δΨ.
    fixed = [count, count-1, 2*count-1, 3*count-1, 4*count-1]
    free = np.setdiff1d(np.arange(dimension), fixed)
    converted = []
    for block in blocks:
        matrix = coo_matrix((np.ravel(block), (rows, cols)),
                            shape=(dimension, dimension)).tocsc()
        converted.append(matrix[free][:, free])
    s, d, m = converted
    mesh = np.r_[0., (edges[:-1, None] + (1 + nodes[1:]) * half[:, None]).ravel()]
    return s, d-d.T, m, free, mesh


def modes(system, shift, number=8):
    """Решает (S+sJ−s²M)q=0, включая обе строки связей при сингулярном M."""
    stiffness, skew, mass = system[:3]
    n = mass.shape[0]
    shifted = (stiffness + shift*skew - shift**2*mass).astype(complex)
    factor = splu(shifted.tocsc())
    def apply(vector):
        first, second = vector[:n], vector[n:]
        state = factor.solve(mass @ second - (skew - shift*mass) @ first)
        return np.r_[state, first + shift*state]
    inverse = LinearOperator((2*n, 2*n), matvec=apply, dtype=complex)
    seed = np.random.default_rng(12).standard_normal(2*n)
    vals, vectors = eigs(inverse, k=number, which='LM', v0=seed, tol=2e-10)
    frequencies = shift + 1 / vals
    return frequencies, vectors[:n]


def sampled_mode(system, vector, degree=4):
    """Поля моды в квадратурных точках, включая устранённые краевые значения."""
    free, mesh = system[3:]
    count = len(mesh)
    full = np.zeros(5*count-1, dtype=complex)
    full[free] = vector
    # Амплитуда в центре при фиксированном радиусе инвариантна на стационарном фоне.
    full /= full[2*count]
    points, weights = leggauss(degree + 3)
    nodes = -np.cos(np.linspace(0, np.pi, degree + 1))
    shapes = BarycentricInterpolator(nodes, np.eye(degree + 1))(points)
    local = BarycentricInterpolator(leggauss(degree)[0], np.eye(degree))(points)
    edges = mesh[::degree]
    half = np.diff(edges) / 2
    ids = degree * np.arange(len(half))[:, None] + np.arange(degree + 1)
    fields = [(full[offset*count + ids] @ shapes.T).ravel() for offset in range(4)]
    fields.insert(1, (full[4*count:].reshape(-1, degree) @ local.T).ravel())
    radii = (edges[:-1, None] + half[:, None]*(1 + points)).ravel()
    return radii, (half[:, None] * weights).ravel(), fields


def constraint_error(system, exponent, vector):
    stiffness, skew, mass, free, mesh = system
    pencil = stiffness + exponent*skew - exponent**2*mass
    residual = np.abs(pencil @ vector)
    bound = (abs(stiffness) + abs(exponent)*abs(skew) + abs(exponent)**2*abs(mass)) @ abs(vector)
    count = len(mesh)
    # Раздельная нормировка не даёт динамическим строкам скрыть невязку связей.
    return [max(residual[part]) / max(bound[part]) for part in
            (free < count, (free >= count) & (free < 2*count), free >= 2*count)]
