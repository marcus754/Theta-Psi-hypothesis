"""Реальная амплитудная связь Ψ с изменением компонент Θ.

Структурная проверка нового нелинейного класса, не готовый лагранжиан
гипотезы. Функция B(u) и полная система связей ещё подлежат выводу.
"""

import sympy as sp


def parity_and_phase():
    """Проверить зарядовую чётность и неизменность фазового заряда."""
    x, y, dx, dy, connection, rate, weight = sp.symbols(
        "x y x_t y_t A s Z", real=True, nonzero=True
    )
    added = weight/(2*rate)*(
        2*connection*(x*dx+y*dy)+connection**2*(x*x+y*y)
    )
    conjugated = added.subs({y: -y, dy: -dy}, simultaneous=True)
    # Генератор поворота двух компонент — тот же фазовый заряд.
    kinetic = weight/(2*rate)*((dx+connection*x)**2+(dy+connection*y)**2)
    charge = x*sp.diff(kinetic, dy)-y*sp.diff(kinetic, dx)
    return {
        "conjugation_residual": sp.simplify(added-conjugated),
        "charge_residual": sp.simplify(charge-weight/rate*(x*dy-y*dx)),
        "vacuum_added_term": added.subs({x: 0, y: 0, dx: 0, dy: 0}),
        "static_amplitude_added_term": added.subs(connection, 0),
    }


def amplitude_constraints():
    """Первичные связи и их скобки в изолированном кинетическом блоке."""
    r, u, y, phi = sp.symbols("R u y phi", real=True, nonzero=True)
    dr, du, dy, dphi = sp.symbols("R_t u_t y_t phi_t", real=True)
    rate, weight, mu = sp.symbols("s Z mu", positive=True)
    b = sp.Function("B")(u)
    kinetic = weight/(2*rate)*((dr+r*b*dy)**2+r*r*dphi*dphi)
    lagrangian = kinetic-weight*rate*mu**2*r*r/2
    momenta = [sp.diff(lagrangian, velocity) for velocity in (dr, du, dy, dphi)]
    p_r, p_u, p_y, charge = sp.symbols("P_R P_u P_y Q", real=True)
    constraints = [p_u, p_y-r*b*p_r]
    coordinates, canonical = (r, u, y, phi), (p_r, p_u, p_y, charge)

    def bracket(left, right):
        return sp.simplify(sum(
            sp.diff(left, q)*sp.diff(right, p)
            -sp.diff(left, p)*sp.diff(right, q)
            for q, p in zip(coordinates, canonical)
        ))

    solved = {
        dr: rate*p_r/weight-r*b*dy,
        dphi: rate*charge/(weight*r*r),
    }
    energy = sp.simplify((
        p_r*dr+r*b*p_r*dy+charge*dphi-lagrangian
    ).subs(solved))
    expected = rate/(2*weight)*(p_r*p_r+charge*charge/(r*r))
    expected += weight*rate*mu**2*r*r/2
    return {
        "amplitude_primary_residual": sp.simplify(momenta[2]-r*b*momenta[0]),
        "clock_primary_momentum": momenta[1],
        "curvature_bracket": bracket(*constraints),
        "curvature_expected": r*p_r*sp.diff(b, u),
        "energy_residual": sp.simplify(energy-expected),
        "amplitude_hessian_rank": sp.hessian(kinetic, (dr, du, dy)).rank(),
        "static_rank_degeneracy": bracket(*constraints).subs(p_r, 0),
    }


def weak_limit_and_static_variations():
    """Проверить явный пример B=λu², не выбирая его сильнополевым законом."""
    time, small, strength = sp.symbols("t eps lambda", real=True)
    u, y, r = [sp.Function(name)(time) for name in ("u", "y", "R")]
    connection = strength*u*u*sp.diff(y, time)
    added = connection*r*sp.diff(r, time)+connection**2*r*r/2

    def euler(field):
        return sp.diff(added, field)-sp.diff(
            sp.diff(added, sp.diff(field, time)), time
        )

    static_rules = {
        sp.diff(q, time, order): 0
        for q in (u, y, r) for order in (1, 2)
    }
    static_residuals = [sp.simplify(euler(q).subs(static_rules)) for q in (u, y, r)]
    # При u,y=O(eps) новый член не меняет квадратичное слабое действие.
    scaled = sp.expand(added.subs({u: small*u, y: small*y}).doit())
    quadratic = sp.diff(scaled, small, 2).subs(small, 0)
    return static_residuals, sp.simplify(quadratic)


def joint_energy_constraint():
    """Добавить известную собственную скорость Θ до преобразования Лежандра."""
    n, z, k, r = sp.symbols("N Z K R", nonzero=True)
    dr, dq, dphi = sp.symbols("R_t q_t phi_t", real=True)
    p, pq, charge, potential, b = sp.symbols("P P_q Q V B", real=True)
    lagrangian = (
        z*((dr+r*b*dq)**2+r*r*dphi**2)/(2*n)
        +k*dq*dq/(2*n)-n*potential
    )
    solved = {
        dq: n*(pq-r*b*p)/k,
        dr: n*p/z-r*b*n*(pq-r*b*p)/k,
        dphi: n*charge/(z*r*r),
    }
    energy = sp.simplify((p*dr+pq*dq+charge*dphi-lagrangian).subs(solved))
    expected = n*(
        (p*p+charge*charge/(r*r))/(2*z)
        +(pq-r*b*p)**2/(2*k)+potential
    )
    return sp.simplify(energy-expected)


def clock_dependence_selection():
    """Сохранить энергетическую поверхность даже с общим ненулевым весом."""
    n = sp.Symbol("N", positive=True)
    z, k, b, potential = [sp.Function(name)(n) for name in ("Z", "K", "B", "V")]
    r, p, pq, charge, multiplier = sp.symbols("R P P_q Q a", nonzero=True)
    constraint = (
        (p*p+charge*charge/(r*r))/(2*z)
        +(pq-r*b*p)**2/(2*k)+potential
    )
    polynomial = sp.Poly(
        sp.diff(constraint, n)-multiplier*constraint, p, pq, charge
    )
    k_condition = sp.solve(
        polynomial.coeff_monomial(pq*pq), sp.diff(k, n)
    )[0]
    mixed = sp.simplify(polynomial.coeff_monomial(p*pq).subs(sp.diff(k, n), k_condition))
    selected_b_derivative = sp.solve(mixed, sp.diff(b, n))[0]
    selected_z_derivative = sp.solve(
        polynomial.coeff_monomial(charge*charge), sp.diff(z, n)
    )[0]
    weight_rules = {
        sp.diff(k, n): k_condition,
        sp.diff(z, n): selected_z_derivative,
        sp.diff(b, n): selected_b_derivative,
        sp.diff(potential, n): multiplier*potential,
    }
    return {
        "kinetic_weight_condition": k_condition,
        "mixed_residual": mixed,
        "connection_clock_derivative": selected_b_derivative,
        "bulk_energy_extra_source": sp.simplify(
            n*sp.diff(constraint, n)
        ),
        "full_weight_residual": sp.simplify(polynomial.as_expr().subs(weight_rules)),
    }


def spatial_directional_connection():
    """Нелинейная связь двух нечасовых компонент Θ не требует B(N)."""
    n, sigma, chi, r = sp.symbols("N sigma chi R", nonzero=True)
    dn, dsigma, dchi, dr = sp.symbols("N_t sigma_t chi_t R_t", real=True)
    z, k = sp.symbols("Z K", nonzero=True)
    b = sp.Function("B")(sigma)
    lagrangian = z*(dr+r*b*dchi)**2/(2*n)+k*dsigma**2/(2*n)
    amplitude_momentum = sp.diff(lagrangian, dr)
    return {
        "clock_momentum": sp.diff(lagrangian, dn),
        "directional_primary_residual": sp.simplify(
            sp.diff(lagrangian, dchi)-r*b*amplitude_momentum
        ),
        "curvature": sp.diff(b, sigma),
        "kinetic_rank": sp.hessian(lagrangian, (dr, dsigma, dchi, dn)).rank(),
    }


def secondary_directional_constraint():
    """Локальное условие ориентации следует из сохранения первичной связи."""
    r, sigma, chi, phi = sp.symbols("R sigma chi phi", nonzero=True)
    pr, psigma, pchi, charge = sp.symbols("P_R P_sigma P_chi Q", real=True)
    b = sp.Function("B")(sigma)
    energy = sp.Function("C")(r, sigma, chi, pr, psigma, charge)
    primary = pchi-r*b*pr
    coordinates = (r, sigma, chi, phi)
    momenta = (pr, psigma, pchi, charge)

    def bracket(left, right):
        return sp.simplify(sum(
            sp.diff(left, q)*sp.diff(right, p)-sp.diff(left, p)*sp.diff(right, q)
            for q, p in zip(coordinates, momenta)
        ))

    secondary = (
        sp.diff(energy, chi)
        +b*(pr*sp.diff(energy, pr)-r*sp.diff(energy, r))
        +r*sp.diff(b, sigma)*pr*sp.diff(energy, psigma)
    )
    return sp.simplify(bracket(primary, energy)+secondary)


def stationary_full_constraint_pair():
    """Ранг пары связей локального блока на покойной фазе Ψ, не всей теории."""
    r, sigma, chi, phi = sp.symbols("R sigma chi phi", real=True, nonzero=True)
    pr, psigma, pchi, charge = sp.symbols("P_R P_sigma P_chi Q", real=True)
    mu, k = sp.symbols("mu K", nonzero=True)
    b = sp.Function("B")(sigma)
    potential = sp.Function("V")(sigma)
    # Минимальная фазовая часть (16) без пространственного градиента Ψ.
    energy = (
        sp.cosh(2*chi)*(pr**2+charge**2/r**2)/2
        +mu**2*r**2/2+psigma**2/(2*k)+potential
    )
    primary = pchi-r*b*pr
    coordinates, momenta = (r, sigma, chi, phi), (pr, psigma, pchi, charge)

    def bracket(left, right):
        return sp.expand(sum(
            sp.diff(left, q)*sp.diff(right, p)-sp.diff(left, p)*sp.diff(right, q)
            for q, p in zip(coordinates, momenta)
        ))

    secondary = -bracket(primary, energy)
    # Подстановка производится ПОСЛЕ вычисления скобки.
    stationary_rules = {pr: 0, psigma: 0, chi: 0, charge: mu*r*r}
    pair = sp.simplify(bracket(primary, secondary).subs(stationary_rules))
    expected = -2*mu**2*r**2*(1+2*b*b)
    return {
        "stationary_secondary": sp.simplify(secondary.subs(stationary_rules)),
        "constraint_pair_bracket": pair,
        "constraint_pair_residual": sp.simplify(pair-expected),
        "determinant": sp.simplify(pair*pair),
    }


def matter_euler_correction():
    """Вывести полную добавку к уравнению действительной компоненты Ψ."""
    time = sp.Symbol("t", real=True)
    weight, connection, psi = [sp.Function(q)(time) for q in ("F", "a", "psi")]
    velocity = sp.diff(psi, time)
    added = weight*(connection*psi*velocity+connection**2*psi**2/2)
    correction = sp.diff(added, psi)-sp.diff(sp.diff(added, velocity), time)
    expected = (weight*connection**2-sp.diff(weight*connection, time))*psi
    return sp.simplify(correction-expected)


def curvature_feedback():
    """Вывести обе сопряжённые добавки к изменению пространственной части и оси."""
    time = sp.Symbol("t", real=True)
    r, sigma, chi, phi = [sp.Function(q)(time) for q in ("R", "sigma", "chi", "phi")]
    b, weight = sp.Function("B")(sigma), sp.Function("F")(sigma, chi)
    a = b*sp.diff(chi, time)
    amplitude_velocity = sp.diff(r, time)+r*a
    kinetic = weight*(amplitude_velocity**2+r*r*sp.diff(phi, time)**2)/2

    def euler(field):
        return sp.diff(kinetic, field)-sp.diff(
            sp.diff(kinetic, sp.diff(field, time)), time
        )

    norm = amplitude_velocity**2+r*r*sp.diff(phi, time)**2
    prefactor = weight*r*amplitude_velocity*sp.diff(b, sigma)
    sigma_force = prefactor*sp.diff(chi, time)
    chi_force = -prefactor*sp.diff(sigma, time)
    return {
        "spatial_residual": sp.simplify(
            euler(sigma)-sp.diff(weight, sigma)*norm/2-sigma_force
        ),
        "directional_residual": sp.simplify(
            euler(chi)-r*b*euler(r)
            -(sp.diff(weight, chi)/2-weight*b)*norm-chi_force
        ),
        "curvature_work": sp.simplify(
            sigma_force*sp.diff(sigma, time)+chi_force*sp.diff(chi, time)
        ),
    }
