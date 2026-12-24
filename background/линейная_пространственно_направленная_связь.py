"""Общий слабый пространственный и направленный отклик Θ.

Вывод строится из фазовых источников Ψ, связи потока и ньютоновской
нормировки. Сильнополевое действие этим сокращением не устанавливается.
"""

import sympy as sp


def deformation_invariant():
    """Отобрать следовой вес ролью продольной ориентации как связи."""
    rate, longitudinal, transverse, weight, gamma = sp.symbols(
        "a q_L q_T lambda gamma", real=True, nonzero=True
    )
    deformation = sp.Matrix([
        [rate-2*longitudinal, -transverse, 0],
        [-transverse, rate, 0], [0, 0, rate],
    ])
    quadratic = sp.expand(
        sp.trace(deformation*deformation)-weight*sp.trace(deformation)**2
    )
    longitudinal_weight = sp.diff(quadratic, longitudinal, 2)/2
    selected_weight = sp.solve(longitudinal_weight, weight)[0]
    selected = sp.expand(quadratic.subs(weight, selected_weight)/(4*gamma))
    return {
        "trace_weight": selected_weight,
        "temporal_coefficient": sp.diff(selected, rate, 2)/2,
        "mixed_coefficient": sp.diff(selected, rate, longitudinal),
        "transverse_coefficient": sp.diff(selected, transverse, 2)/2,
        "longitudinal_coefficient": sp.diff(selected, longitudinal, 2)/2,
    }


def spherical_equations():
    """Варьировать общий сферический лагранжиан с тремя источниками Ψ."""
    time, radius = sp.symbols("t r", positive=True)
    gamma, c = sp.symbols("gamma c", positive=True)
    u, sigma, chi = [sp.Function(q)(time, radius) for q in ("u", "sigma", "chi")]
    energy, stress, current = [
        sp.Function(q)(time, radius) for q in ("E", "T", "j")
    ]
    radial_deformation = sp.diff(sigma, time)/c-2*sp.diff(chi, radius)
    angular_deformation = sp.diff(sigma, time)/c-2*chi/radius
    kinetic = (
        radial_deformation**2+2*angular_deformation**2
        -(radial_deformation+2*angular_deformation)**2
    )/(4*gamma)
    spatial = (
        sp.diff(sigma, radius)**2
        -2*sp.diff(u, radius)*sp.diff(sigma, radius)
    )/(2*gamma)
    density = radius**2*(kinetic+spatial+u*energy+sigma*stress+2*c*chi*current)

    def euler(field):
        return sp.simplify(
            sp.diff(density, field)
            -sp.diff(sp.diff(density, sp.diff(field, time)), time)
            -sp.diff(sp.diff(density, sp.diff(field, radius)), radius)
        )

    def laplacian(field):
        return sp.diff(field, radius, 2)+2*sp.diff(field, radius)/radius

    divergence = sp.diff(chi, radius)+2*chi/radius
    expected = {
        "energy": radius**2/gamma*(laplacian(sigma)+gamma*energy),
        "flow": 2*c*radius**2*(
            current-sp.diff(sigma, radius, time)/(gamma*c**2)
        ),
        "spatial": radius**2/gamma*(
            laplacian(u-sigma)+3*sp.diff(sigma, time, 2)/c**2
            -2*sp.diff(divergence, time)/c+gamma*stress
        ),
    }
    return {
        "residuals": [
            sp.simplify(euler(field)-expected[key])
            for field, key in ((u, "energy"), (chi, "flow"), (sigma, "spatial"))
        ],
        "flow_equation": sp.simplify(euler(chi)),
        "flow_spatial_second_derivative": sp.diff(euler(chi), sp.diff(chi, radius, 2)),
        "density": density,
    }


def energy_flow_compatibility():
    """Продольная связь согласуется с производной энергетической."""
    gamma, c, mixed = sp.symbols("gamma c D", positive=True)
    # Δσdot=gamma*c² div(j); вариация D σdot div(χ)+2c χ·j.
    fixed_mixed = sp.solve(2*c/mixed-gamma*c**2, mixed)[0]
    invariant_mixed = deformation_invariant()["mixed_coefficient"]
    # В инварианте a=σdot/c.
    invariant_mixed = invariant_mixed.subs(
        next(x for x in invariant_mixed.free_symbols if str(x) == "gamma"), gamma
    )/c
    return sp.simplify(fixed_mixed-invariant_mixed)


def static_correspondence():
    """Свет и часы следуют из u=σ=GM/(c²r) в холодном пределе."""
    impact, mass, gravity, c, z = sp.symbols("b M G c z", positive=True)
    potential_sum_gradient = (
        2*gravity*mass/c**2*impact/(impact**2+z**2)**sp.Rational(3, 2)
    )
    angle = 2*sp.integrate(potential_sum_gradient, (z, 0, sp.oo))
    return sp.simplify(angle)


def transverse_source(prefix):
    """Сохраняющийся источник стационарной гармоники вдоль третьей оси."""
    e, x, y, xx, xy, yy = sp.symbols(prefix+"0:6", real=True)
    return sp.Matrix([[e, x, y, 0], [x, xx, xy, 0], [y, xy, yy, 0], [0]*4])


def mutual_response(first, second, coefficients=(1, -4, 2, -1)):
    """Смешанный член с вынесенной общей пространственной зависимостью."""
    a, b, c, d = coefficients
    e1, e2 = first[0, 0], second[0, 0]
    f1, f2 = first[1:, 0], second[1:, 0]
    stress1, stress2 = first[1:, 1:], second[1:, 1:]
    p1, p2 = stress1.trace(), stress2.trace()
    return sp.expand(e1*e2+a*(e1*p2+e2*p1)+b*f1.dot(f2)
                     +c*(stress1*stress2).trace()+d*p1*p2)


def boost_constraints():
    """Определить свободные коэффициенты из нулевой вариации по быстроте."""
    first, second = transverse_source("p"), transverse_source("q")
    a, b, c, d = sp.symbols("A B C D")
    equations = []
    for axis in (1, 2):
        generator = sp.zeros(4)
        generator[0, axis] = generator[axis, 0] = 1
        variation = mutual_response(generator*first+first*generator.T, second, (a, b, c, d))
        variation += mutual_response(first, generator*second+second*generator.T, (a, b, c, d))
        equations.extend(sp.Poly(variation, *sorted(first.free_symbols | second.free_symbols,
                                                   key=str)).coeffs())
    solution, = sp.solve(equations, (b, c, d), dict=True)
    return a, tuple(solution[k] for k in (b, c, d))


def finite_boost(axis, beta):
    """Общая смена инерциального наблюдателя вдоль одной оси."""
    gamma = 1/sp.sqrt(1-beta**2)
    matrix = sp.eye(4)
    matrix[0, 0] = matrix[axis, axis] = gamma
    matrix[axis, 0] = matrix[0, axis] = gamma*beta
    return matrix


def phase_sensitivity():
    """Три сравнения фазовых часов при одном начальном состоянии, c=M=1."""
    s, light, n, speed, beta, p = sp.symbols("s r n V beta p", positive=True)
    energy = sp.sqrt(s**2+light**2*p**2)
    phase = sp.simplify(energy-p*energy.diff(p))
    momentum = s*speed/(light*sp.sqrt(light**2-speed**2))
    fixed_path = sp.simplify(phase.subs(p, momentum))
    fixed_local = sp.simplify(fixed_path.subs(speed, beta*light))

    def sensitivity(rate):
        return sp.factor((s*rate.diff(s)+n*light*rate.diff(light))/rate)

    return n, beta, (
        sp.factor(sensitivity(fixed_path).subs(speed, beta*light)),
        sensitivity(fixed_local),
        sp.factor(sensitivity(phase).subs(p, momentum).subs(speed, beta*light)),
    )


def cold_pair_response(beta, weight):
    """Смешанное действие в покое первого источника при произвольном A."""
    source = sp.diag(1, 0, 0, 0)
    transform = finite_boost(1, beta)
    probe = transform*source*transform.T
    coefficients = (weight, -2*(1+weight), 1+weight, -weight)
    return sp.factor(mutual_response(source, probe, coefficients))
