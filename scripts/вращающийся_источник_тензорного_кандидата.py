"""Символьный вывод слабого поля медленно вращающегося источника Θ–Ψ."""

import sympy as sp


def linear_source_equation():
    """Стационарное уравнение смешанной компоненты и его функция Грина."""
    gravitation, c = sp.symbols("G c", positive=True)
    source_coefficient = 16 * sp.pi * gravitation / c**3
    green_coefficient = -source_coefficient / (4 * sp.pi)
    return {
        "gravitation": gravitation,
        "c": c,
        "source_coefficient": source_coefficient,
        "green_coefficient": sp.simplify(green_coefficient),
    }


def stationary_current_moment():
    """Первый ненулевой мультиполь сохраняющегося тока импульса."""
    j_1, j_2, j_3 = sp.symbols("J_1:4", real=True)
    angular = sp.Matrix([j_1, j_2, j_3])
    moment = sp.Matrix(3, 3, lambda i, j: -sp.Rational(1, 2) * sum(
        sp.LeviCivita(i, j, k) * angular[k] for k in range(3)
    ))
    reconstructed = sp.Matrix(3, 1, lambda k, _: sum(
        sp.LeviCivita(k, ell, m) * moment[m, ell]
        for ell in range(3) for m in range(3)
    ))
    return {
        "angular": angular,
        "moment": moment,
        "symmetric_part": sp.simplify(moment + moment.T),
        "reconstructed_angular": sp.simplify(reconstructed),
    }


def far_rotation_field():
    """Дипольное поле w и его вихрь вне источника."""
    x, y, z = sp.symbols("x y z", real=True)
    j_1, j_2, j_3 = sp.symbols("J_1:4", real=True)
    gravitation, c = sp.symbols("G c", positive=True)
    position = sp.Matrix([x, y, z])
    angular = sp.Matrix([j_1, j_2, j_3])
    radius = sp.sqrt(position.dot(position))
    field = -2 * gravitation * angular.cross(position) / (c**3 * radius**3)
    curl = sp.Matrix([
        sp.diff(field[2], y) - sp.diff(field[1], z),
        sp.diff(field[0], z) - sp.diff(field[2], x),
        sp.diff(field[1], x) - sp.diff(field[0], y),
    ])
    dipole_shape = (
        3 * position * angular.dot(position) / radius**2 - angular
    ) / radius**3
    expected_curl = -2 * gravitation * dipole_shape / c**3
    return {
        "position": position,
        "angular": angular,
        "radius": radius,
        "field": field,
        "curl": sp.simplify(curl),
        "dipole_shape": dipole_shape,
        "expected_curl": expected_curl,
    }


def packet_hamiltonian():
    """Разложение собственного темпа пакета и преобразование Лежандра."""
    mass, c, potential = sp.symbols("m c Phi", positive=True)
    velocity_squared, field_velocity = sp.symbols("v_sq w_dot_v", real=True)
    epsilon = sp.symbols("epsilon", real=True)
    rate_squared = 1 + epsilon * (
        -2 * potential / c**2
        - velocity_squared / c**2
        - 2 * field_velocity / c
    )
    lagrangian_series = sp.series(
        -mass * c**2 * sp.sqrt(rate_squared), epsilon, 0, 2
    ).removeO().subs(epsilon, 1)

    p_squared, field_momentum = sp.symbols("p_sq w_dot_p", real=True)
    hamiltonian = (
        mass * c**2 + p_squared / (2 * mass)
        - mass * potential - c * field_momentum
    )
    return {
        "mass": mass,
        "c": c,
        "potential": potential,
        "rate_squared": rate_squared.subs(epsilon, 1),
        "lagrangian": sp.expand(lagrangian_series),
        "hamiltonian": hamiltonian,
        "rotation_lagrangian_coefficient": sp.diff(
            lagrangian_series, field_velocity
        ),
        "rotation_hamiltonian_coefficient": sp.diff(
            hamiltonian, field_momentum
        ),
    }


def orbital_precession():
    """Прецессия орбитального момента от выведенного поля w."""
    x, y, z, p_x, p_y, p_z = sp.symbols(
        "x y z p_x p_y p_z", real=True
    )
    gravitation, c = sp.symbols("G c", positive=True)
    position = sp.Matrix([x, y, z])
    momentum = sp.Matrix([p_x, p_y, p_z])
    angular_source = sp.Matrix(sp.symbols("J_1:4", real=True))
    angular_orbit = position.cross(momentum)
    radius = sp.sqrt(position.dot(position))
    hamiltonian = (
        2 * gravitation * angular_source.dot(angular_orbit)
        / (c**2 * radius**3)
    )

    def bracket(left, right):
        return sum(
            sp.diff(left, q) * sp.diff(right, p)
            - sp.diff(left, p) * sp.diff(right, q)
            for q, p in zip(position, momentum)
        )

    torque = sp.Matrix([
        bracket(component, hamiltonian) for component in angular_orbit
    ])
    expected = (
        2 * gravitation * angular_source.cross(angular_orbit)
        / (c**2 * radius**3)
    )
    semi_major, eccentricity = sp.symbols("a e", positive=True)
    averaged_rate = (
        2 * gravitation * angular_source
        / (c**2 * semi_major**3 * (1 - eccentricity**2)**sp.Rational(3, 2))
    )
    return {
        "angular_orbit": angular_orbit,
        "hamiltonian": hamiltonian,
        "torque": sp.simplify(torque),
        "expected_torque": expected,
        "averaged_rate": averaged_rate,
    }


def axis_precession():
    """Отклик малой составной оси на неоднородность поля w."""
    rotation = far_rotation_field()
    gravitation = next(symbol for symbol in rotation["field"].free_symbols
                       if symbol.name == "G")
    c = next(symbol for symbol in rotation["field"].free_symbols
             if symbol.name == "c")
    rate = sp.simplify(-c * rotation["curl"] / 2)
    expected = sp.simplify(
        gravitation * rotation["dipole_shape"] / c**2
    )
    return {
        "rate": rate,
        "expected": expected,
        "coupling_to_curl": -c / 2,
    }

