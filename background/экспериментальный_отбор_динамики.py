"""Проверка преобразования прежнего действия и его наблюдаемых ограничений.

Новых членов действия нет. Постньютоновские выражения применимы только
к явно указанному минимальному материальному подклассу и регулярной ветви.
"""

import sympy as s


def parameters():
    return s.symbols("F ca ct cs cw", nonzero=True)


def coefficient_map():
    f, ca, ct, cs, cw = parameters()
    aa, ss, tt, ww = ca/(2*f), 2-cs/(2*f), -4-3*ct/(2*f), 2-cw/(2*f)
    c1, c3 = (ss+ww)/2, (ss-ww)/2
    c2, c4 = (tt-ss)/3, aa-c1
    return (f, ca, ct, cs, cw), (aa, ss, tt, ww), (c1, c2, c3, c4)


def connection_identity():
    """Независимые первые производные в нормальном базисе Θ."""
    n = s.Matrix([1, 0, 0, 0])
    gi = s.diag(-1, 1, 1, 1)
    nn = s.zeros(4)
    for a in range(4):
        for i in range(1, 4):
            nn[a, i] = s.Symbol(f"N{a}{i}")
    sym, twist = s.zeros(4), s.zeros(4)
    for a in range(1, 4):
        for b in range(1, 4):
            sym[a, b] = (nn[a, b]+nn[b, a])/2
            twist[a, b] = (nn[a, b]-nn[b, a])/2
    acc = s.Matrix([0, nn[0, 1], nn[0, 2], nn[0, 3]])
    dg = [[[-2*(nn[c, a]*n[b]+n[a]*nn[c, b])
            for b in range(4)] for a in range(4)] for c in range(4)]
    cc = [[[2*sym[a, b]*n[c]-2*n[a]*n[b]*acc[c]
            - 2*n[b]*twist[a, c]-2*n[a]*twist[b, c]
            for b in range(4)] for a in range(4)] for c in range(4)]
    differences = []
    for c in range(4):
        for a in range(4):
            for b in range(4):
                direct = sum(gi[c, d]*(dg[a][b][d]+dg[b][a][d]
                                       - dg[d][a][b])/2 for d in range(4))
                differences.append(s.expand(direct-cc[c][a][b]))
    quadratic = 0
    for c in range(4):
        for a in range(4):
            for b in range(4):
                dgi = -2*(nn[c, a]*n[b]+n[a]*nn[c, b])
                quadratic -= dgi*cc[c][a][b]
                quadratic -= sum(gi[a, b]*cc[c][b][d]*cc[d][a][c]
                                 for d in range(4))
    contraction = s.Matrix([sum(gi[a, b]*cc[c][a][b]
                                for a in range(4) for b in range(4))
                            for c in range(4)])
    expected = 2*s.trace(sym)*n+2*acc
    return {
        "connection": differences,
        "quadratic": s.expand(quadratic-4*s.trace(twist.T*twist)),
        "contraction": s.simplify(contraction-expected),
        "trace": [s.expand(sum(cc[a][a][b] for a in range(4))) for b in range(4)],
    }


def invariant_map():
    """Четыре скалярных сокращения ∇u в исходных инвариантах."""
    (f, ca, ct, cs, cw), _, (c1, c2, c3, c4) = coefficient_map()
    acc, shear, expansion, twist = s.symbols("a2 sigma2 theta2 omega2")
    k1 = -acc+shear+expansion/3+twist
    k2 = expansion
    k3 = shear+expansion/3-twist
    k4 = acc
    expression = -f*(c1*k1+c2*k2+c3*k3-c4*k4)
    expected = (ca*acc+(cs-4*f)*shear
                +(ct+8*f/3)*expansion+(cw-4*f)*twist)/2
    return s.factor(expression-expected)


def observables():
    (f, ca, ct, cs, cw), (aa, ss, tt, ww), ci = coefficient_map()
    denominator = ss+ww-ss*ww
    alpha1 = s.factor((8*ss*ww-4*aa*(ss+ww))/denominator)
    alpha2 = s.factor(alpha1/2-3*(2*ss-aa)*(aa+tt)/((2*ss+tt)*(2-aa)))
    gn = 1/(4*s.pi*(4*f-ca))
    vt2 = 2*f/(cs-2*f)
    return (f, ca, ct, cs, cw), s.Matrix([gn, vt2, alpha1, alpha2]), ci


def published_map_checks():
    params, obs, (c1, c2, c3, c4) = observables()
    f, ca, ct, cs, cw = params
    ppn1 = -8*(c3*c3+c1*c4)/(2*c1-c1*c1+c3*c3)
    ppn2 = ppn1/2-(c1+2*c3-c4)*(2*c1+3*c2+c3+c4)/(
        (c1+c2+c3)*(2-c1-c4))
    speeds = [1/(1-c1-c3),
              (2*c1-c1*c1+c3*c3)/(2*(c1+c4)*(1-c1-c3)),
              (c1+c2+c3)*(2-c1-c4)/(
                  (c1+c4)*(1-c1-c3)*(2+c1+c3+3*c2))]
    original = [2*f/(cs-2*f),
                (2*f*cs/(cs-2*f)-cw)/(2*ca),
                2*f*(4*f-ca)*(3*ct+2*cs)/(
                    3*ca*(cs-2*f)*(3*ct+4*f))]
    return [s.factor(obs[2]-ppn1), s.factor(obs[3]-ppn2),
            *[s.factor(a-b) for a, b in zip(speeds, original)]]


def rotation_response():
    """Прямое исключение обеих стационарных поперечных переменных."""
    f, ca, ct, cs, cw = parameters()
    w, pi, k, source = s.symbols("w pi k j", nonzero=True)
    lag = k*k*((cs-2*f)*w*w+2*(cs-4*f)*w*pi
               +(cs+cw-8*f)*pi*pi)/4+w*source
    sol = s.solve([s.diff(lag, w), s.diff(lag, pi)], (w, pi))
    keff = cs-2*f-(cs-4*f)**2/(cs+cw-8*f)
    ratio = s.factor((4*f-ca)/(2*keff))
    _, obs, _ = observables()
    return {
        "response": s.factor(sol[w]+2*source/(k*k*keff)),
        "ppn_relation": s.factor(ratio-1-obs[2]/8),
        "luminal_ratio": s.factor(ratio.subs(cs, 4*f)-(1-ca/(4*f))),
    }


def static_second_order():
    """Прямой внешний статический расчёт, после линейного s=u."""
    r, mass, f, ca = s.symbols("r M F ca", positive=True)
    n2, l2 = s.symbols("n2 l2")
    n, l = s.Function("N")(r), s.Function("L")(r)
    lag = r*r*(4*f*s.diff(n, r)*s.diff(l, r)
               + 2*f*n/l*s.diff(l, r)**2
               + ca*l*s.diff(n, r)**2/(2*n))
    coeffs = []
    replacement = {n: 1-mass/r+n2*mass**2/r**2,
                   l: 1+mass/r+l2*mass**2/r**2}
    for field in (n, l):
        euler = s.diff(lag, field)-s.diff(s.diff(lag, s.diff(field, r)), r)
        euler = euler.subs(replacement).doit()
        coeffs.append(s.simplify(
            s.series(euler, mass, 0, 3).removeO().coeff(mass, 2)*r*r))
    solution = s.solve(coeffs, (n2, l2))
    return {
        "lapse": s.factor(solution[n2]-s.Rational(1, 2)),
        "spatial": s.factor(solution[l2]-(4*f+ca)/(16*f)),
    }


def clock_signal_expansion():
    u, v2, gam, bet = s.symbols("u v2 gamma beta")
    a = 1-2*u+2*bet*u*u
    b = 1+2*gam*u
    rate = s.series(s.sqrt(a-b*v2), v2, 0, 2).removeO()
    rate = s.series(rate, u, 0, 2).removeO()
    speed = s.series(s.sqrt(a/b), u, 0, 2).removeO()
    return {
        "rate_at_rest": s.simplify(rate.subs(v2, 0)-(1-u)),
        "signal": s.simplify(speed-(1-(1+gam)*u)),
    }


def sensitivity_ranks():
    params, obs, _ = observables()
    f, ca, ct, cs, cw = params
    jac = obs.jacobian(params)
    regular = {f: 1, ca: 1, ct: -5, cs: 6, cw: 1}
    zero_a = {f: 1, ca: 0, ct: -6, cs: 4, cw: 1}
    return {
        "generic": jac.subs(regular).rank(),
        "zero_a": jac.subs(zero_a).rank(),
        "early_ranks": [jac[:i, :].subs(regular).rank() for i in (1, 2, 3, 4)],
    }


def regular_near_luminal_family():
    """Не выбор законов, а проверка непрерывной свободы внутри интервалов."""
    a, f = s.symbols("A F", positive=True)
    ss, ww, tt = s.S.Zero, a, 3*a/(1-2*a)
    ca, cs, ct, cw = 2*f*a, 2*f*(2-ss), -2*f*(tt+4)/3, 2*f*(2-ww)
    params, obs, _ = observables()
    replacement = dict(zip(params, (f, ca, ct, cs, cw)))
    result = [s.factor(value.subs(replacement, simultaneous=True)) for value in obs]
    scalar_speed = (2*ss+tt)*(2-a)/(3*a*(1-ss)*(2+tt))
    vector_speed = (ss+ww-ss*ww)/(2*a*(1-ss))
    return {
        "alpha1": s.factor(result[2]+4*a),
        "alpha2": s.factor(result[3]),
        "tensor": s.factor(result[1]-1),
        "vector": s.factor(vector_speed-s.Rational(1, 2)),
        "scalar": s.factor(scalar_speed-1),
        "newton": s.factor(result[0]-1/(8*s.pi*f*(2-a))),
    }


def tensor_speed_interval():
    """Точное обращение асимметричного интервала, не замена его на нуль."""
    lower, upper = -s.Rational(3, 10**15), s.Rational(7, 10**16)
    # S=1-v_T^{-2}, cs/F=2(2-S), при c_light=c_g.
    smin = 1-1/(1+lower)**2
    smax = 1-1/(1+upper)**2
    return (smin, smax), (4-2*smax, 4-2*smin)


def tensor_power_ratio():
    """Тензорная мощность сравнивается при одинаковом измеренном G_N."""
    params, obs, _ = observables()
    f, ca, ct, cs, cw = params
    ratio = 1/(16*s.pi*f*obs[0]*s.sqrt(obs[1]))
    expected = (1-ca/(4*f))/s.sqrt(obs[1])
    return s.factor(ratio-expected)


def vacuum_causal_lift():
    """Явные Θ,n и характеристики минимальной Ψ на особой вакуумной ветви."""
    v = s.Symbol("v", real=True)
    theta = s.Matrix([[1+v*v, v], [v, 1]])
    n = s.Matrix([1, 0])
    g = theta-2*n*n.T
    speed = s.Symbol("q")
    roots = s.solve((s.Matrix([1, speed]).T*g*s.Matrix([1, speed]))[0], speed)
    return {
        "determinant": s.factor(theta.det()-1),
        "normalization": s.factor((n.T*theta.inv()*n)[0]-1),
        "characteristics": sorted(roots, key=lambda x: str(x)),
        "expected": sorted([-v-1, -v+1], key=lambda x: str(x)),
    }


def exact_vacuum_radial_check():
    """Вакуумная диагностическая конфигурация; не модель коллапса Ψ."""
    r, angle, rg = s.symbols("r theta rg", positive=True)
    coords = s.symbols("t"), r, angle, s.symbols("phi")
    velocity = s.sqrt(rg/r)
    g = s.Matrix([[velocity**2-1, velocity, 0, 0],
                  [velocity, 1, 0, 0], [0, 0, r*r, 0],
                  [0, 0, 0, r*r*s.sin(angle)**2]])
    inverse = s.simplify(g.inv())
    gamma = [[[s.simplify(sum(
        inverse[a, d]*(s.diff(g[d, c], coords[b])
                       + s.diff(g[d, b], coords[c])
                       - s.diff(g[b, c], coords[d]))/2 for d in range(4)))
        for c in range(4)] for b in range(4)] for a in range(4)]
    ricci = s.zeros(4)
    for a in range(4):
        for b in range(4):
            ricci[a, b] = s.simplify(sum(
                s.diff(gamma[c][a][b], coords[c])
                - s.diff(gamma[c][a][c], coords[b])
                + sum(gamma[c][c][d]*gamma[d][a][b]
                      - gamma[c][b][d]*gamma[d][a][c]
                      for d in range(4)) for c in range(4)))
    return ricci.applyfunc(s.trigsimp)


def homogeneous_gravity_ratio():
    """Из прежней лапсовой связи, не назначение нового космологического члена."""
    a, t, f = s.symbols("A T F")
    ct = -2*f*(t+4)/3
    kinetic_trace = 12*f+9*ct
    gcos = -3/(4*s.pi*kinetic_trace)
    gn = 1/(8*s.pi*f*(2-a))
    return s.factor(gcos/gn-(2-a)/(2+t))
