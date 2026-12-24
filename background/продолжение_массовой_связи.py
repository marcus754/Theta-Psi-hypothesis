"""Проверки продолжения скалярной массовой связи Θ–Ψ.

Вывод и ограничения: docs/01_основы/причинное_отражение.md,
раздел «Продолжение массовой связи: пространство и запаздывание».
Нового законченного действия гипотезы этот модуль не задаёт.
"""

import sympy as sp


def local_variation():
    """Независимая одномерная вариация при rho=rho(u,x), ell=0."""
    x, gamma = sp.symbols("x gamma", real=True, nonzero=True)
    u = sp.Function("u")(x)
    rho = sp.Function("rho")(u, x)
    rate = sp.exp(-u)
    density = rate * rho + rate * sp.diff(u, x)**2 / (2 * gamma)
    # Здесь rho_u — частная производная, x при ней фиксирован.
    euler = sp.diff(density, u) - sp.diff(
        sp.diff(density, sp.diff(u, x)), x
    )
    expected = rate * (
        sp.diff(rho, u) - rho
        + (-sp.diff(u, x, 2) + sp.diff(u, x)**2 / 2) / gamma
    )
    return sp.simplify(euler - expected)


def mass_balance():
    """Интегрированная вариация; оба дальних потока равны Phi."""
    gamma, flux, weighted, source, derivative = sp.symbols(
        "gamma Phi W E_source D", real=True, nonzero=True
    )
    interaction = (flux - weighted) / (2 * gamma)
    # W+Phi=2 gamma (E_source-D), D=int s partial_u rho.
    total = (source + interaction).subs(
        source, (weighted + flux) / (2 * gamma) + derivative
    )
    return sp.simplify(total - flux / gamma)


def wave_hamiltonian():
    """Характеристики реальной компоненты комплексного Ψ при b=0."""
    u, p, gx, c, mu, psi = sp.symbols(
        "u p g c mu psi", real=True
    )
    a = sp.Function("a")(u)
    rho = (p**2 + c**2 * a * gx**2 + mu**2 * psi**2) / 2
    rate = sp.exp(-u)
    h = rate * rho
    speed_squared = sp.diff(h, p, 2) * sp.diff(h, gx, 2)
    return {
        "speed_squared": sp.simplify(speed_squared),
        "mass_defect_density": rate * sp.diff(rho, u),
        "rest_frequency_squared": sp.simplify(
            sp.diff(h, p, 2) * sp.diff(h, psi, 2)
        ),
        "central_speed_squared": speed_squared.subs(a, sp.exp(-2*u)),
        "central_mass_defect_density": sp.simplify(
            (rate * sp.diff(rho, u)).subs(a, sp.exp(-2*u)).doit()
        ),
    }


def augmentation_balance():
    """Условие добавки G, если базовый I[u] оставлен прежним."""
    u, y = sp.symbols("u y", real=True)
    j = sp.Function("J")(y)
    preserving = sp.exp(-u) * j
    stiffness = sp.symbols("kappa", positive=True)
    tied = stiffness * sp.exp(-u) * (y-u)**2 / 2
    return {
        "homogeneous_defect": sp.simplify(
            preserving + sp.diff(preserving, u)
        ),
        "tied_defect": sp.simplify(tied + sp.diff(tied, u)),
        "tied_y_variation": sp.diff(tied, y),
    }


def delayed_quadratic_variation():
    """Временная причинная матрица симметризуется в вариации действия."""
    r0, r1, r2 = sp.symbols("r0 r1 r2", real=True)
    rho = sp.Matrix([r0, r1, r2])
    retarded = sp.Matrix([[0, 0, 0], [1, 0, 0], [2, 1, 0]])
    action = (rho.T * retarded * rho)[0] / 2
    gradient = sp.Matrix([sp.diff(action, r) for r in rho])
    symmetric = (retarded + retarded.T) / 2
    return {
        "gradient": gradient,
        "symmetric_gradient": symmetric * rho,
        "retarded_gradient": retarded * rho,
        "hessian": sp.hessian(action, (r0, r1, r2)),
    }


def two_component_weak_source():
    """Массовый и пространственный хвосты положительной двухполевой пробы."""
    b, d, gamma, energy, gradient = sp.symbols(
        "b d gamma E P", real=True, nonzero=True
    )
    a, spatial_tail = sp.symbols("a A_y", real=True)
    solution = sp.solve([
        a-b*spatial_tail-gamma*energy/(8*sp.pi),
        b*a-d*spatial_tail+gamma*gradient/(16*sp.pi),
    ], (a, spatial_tail))
    cold_ratio = sp.simplify(
        (solution[spatial_tail]/(2*solution[a])).subs(gradient, 0)
    )
    # b=2d даёт y=u в холодном слабом пределе;
    # gamma=gamma_N*(1-4d) нормирует ньютоновское поле.
    gamma_n = sp.symbols("gamma_N", positive=True)
    normalized_tail = sp.simplify(solution[a].subs({
        b: 2*d, gamma: gamma_n*(1-4*d),
    }))
    return {
        "temporal_tail": solution[a],
        "spatial_tail": solution[spatial_tail],
        "cold_ratio": cold_ratio,
        "normalized_temporal_tail": normalized_tail,
        "mass_excess_energy": sp.simplify(
            8*sp.pi*normalized_tail/gamma_n-energy
        ),
        "gradient_matrix": sp.Matrix([[1, b], [b, d]]),
    }


def two_component_linear_variation():
    """Получить (6) вариацией плотности, не подстановкой готовых связей."""
    x, eps, b, d, gamma = sp.symbols("x eps b d gamma", nonzero=True)
    v, y = sp.Function("v")(x), sp.Function("y")(x)
    source, pressure = sp.Function("e")(x), sp.Function("p")(x)
    dv, dy = sp.diff(v, x), sp.diff(y, x)
    density = v**2*(source-pressure*y) + 2/gamma*(
        dv**2+2*b*v*dv*dy+d*v**2*dy**2
    )
    v1, y1 = sp.Function("V")(x), sp.Function("Y")(x)
    expected = [
        2*source-4/gamma*(sp.diff(v1, x, 2)+b*sp.diff(y1, x, 2)),
        -pressure-4/gamma*(b*sp.diff(v1, x, 2)+d*sp.diff(y1, x, 2)),
    ]
    residuals = []
    for field, target in zip((v, y), expected):
        equation = sp.diff(density, field)-sp.diff(
            sp.diff(density, sp.diff(field, x)), x
        )
        perturbed = equation.subs({
            v: 1+eps*v1, y: eps*y1,
            source: eps*source, pressure: eps*pressure,
        }).doit()
        linear = sp.diff(perturbed, eps).subs(eps, 0)
        residuals.append(sp.simplify(linear-target))
    return residuals


def exact_two_component_mass():
    """Точное тождество с обоими поверхностными потоками F2."""
    a, ay, b, d, gamma, pressure = sp.symbols(
        "a A_y b d gamma P", real=True, nonzero=True
    )
    energy = 8*sp.pi*(a-b*ay)/gamma
    normalized_mass_energy = 8*sp.pi*(1-4*d)*a/gamma
    # Интеграл полного уравнения y, затем холодная нормировка b=2d.
    ay_on_equation = (b*a+gamma*pressure/(16*sp.pi))/d
    excess = sp.simplify(
        (normalized_mass_energy-energy).subs(ay, ay_on_equation).subs(b, 2*d)
    )
    return excess


def scalar_full_variation():
    """Проверить собственные канонические и полевые уравнения F0."""
    x, gamma, mu = sp.symbols("x gamma mu", positive=True)
    psi, v = sp.Function("psi")(x), sp.Function("v")(x)
    momentum = sp.Symbol("pi", real=True)
    rho = (momentum**2+sp.diff(psi, x)**2+mu**2*psi**2)/2
    density = v**2*rho+2*sp.diff(v, x)**2/gamma
    field_equation = sp.diff(density, v)-sp.diff(
        sp.diff(density, sp.diff(v, x)), x
    )
    momentum_dot = -sp.diff(density, psi)+sp.diff(
        sp.diff(density, sp.diff(psi, x)), x
    )
    return {
        "constraint_residual": sp.simplify(
            field_equation-(2*v*rho-4*sp.diff(v, x, 2)/gamma)
        ),
        "momentum_residual": sp.simplify(
            momentum_dot-(sp.diff(v**2*sp.diff(psi, x), x)-v**2*mu**2*psi)
        ),
        "clock_residual": sp.simplify(
            sp.diff(density, momentum)-v**2*momentum
        ),
    }
