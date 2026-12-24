"""Символьные проверки пространственной амплитудной связи Θ–Ψ.

Проверяются формулы исследовательского отчёта, не выбирается новый закон
физического ядра. Сравнительные σ,χ в условных расчётах считаются заданными
координатами сокращения Θ; их полная тензорная карта ещё не определена.
"""

import sympy as sp


def _euler(lagrangian, field, coordinates):
    return sp.diff(lagrangian, field) - sum(
        sp.diff(sp.diff(lagrangian, sp.diff(field, coord)), coord)
        for coord in coordinates
    )


def real_connection_euler():
    """Вариация действительной компоненты с обеими производными."""
    t, x = sp.symbols("t x", real=True)
    f, h, v, a, b, psi = [
        sp.Function(name)(t, x)
        for name in ("f", "h", "v", "a", "b", "psi")
    ]
    lagrangian = (
        f * (sp.diff(psi, t) + a * psi) ** 2 / 2
        - h * (sp.diff(psi, x) + b * psi) ** 2 / 2
        - v * psi**2 / 2
    )
    expected = (
        -sp.diff(f * sp.diff(psi, t), t)
        + sp.diff(h * sp.diff(psi, x), x)
        - v * psi
        + (f * a**2 - sp.diff(f * a, t)
           - h * b**2 + sp.diff(h * b, x)) * psi
    )
    actual = _euler(lagrangian, psi, (t, x))
    return sp.simplify(actual - expected)


def phase_current():
    """Вещественная связь сокращается в токе обеих компонент Ψ."""
    q1, q2, v1, v2, w1, w2, a, b, f, h = sp.symbols(
        "q1 q2 v1 v2 w1 w2 a b f h", real=True
    )
    lagrangian = (
        f * ((v1 + a*q1)**2 + (v2 + a*q2)**2) / 2
        - h * ((w1 + b*q1)**2 + (w2 + b*q2)**2) / 2
    )
    jt = q1*sp.diff(lagrangian, v2)-q2*sp.diff(lagrangian, v1)
    jx = q1*sp.diff(lagrangian, w2)-q2*sp.diff(lagrangian, w1)
    conjugated = lagrangian.subs(
        {q2: -q2, v2: -v2, w2: -w2}, simultaneous=True
    )
    return {
        "time_residual": sp.expand(jt-f*(q1*v2-q2*v1)),
        "space_residual": sp.expand(jx+h*(q1*w2-q2*w1)),
        "conjugation_residual": sp.expand(lagrangian-conjugated),
    }


def pullback_sources():
    """Оба пространственных источника Θ из одного амплитудного члена."""
    t, x = sp.symbols("t x", real=True)
    r, sigma, chi, phi = [
        sp.Function(name)(t, x) for name in ("R", "sigma", "chi", "phi")
    ]
    f, h = sp.Function("f")(t, x), sp.Function("h")(t, x)
    b = sp.Function("B")(sigma)
    yt = sp.diff(r, t)+r*b*sp.diff(chi, t)
    yx = sp.diff(r, x)+r*b*sp.diff(chi, x)
    lagrangian = (
        f*(yt**2+r**2*sp.diff(phi, t)**2)/2
        - h*(yx**2+r**2*sp.diff(phi, x)**2)/2
    )
    it, ix = f*r*yt, -h*r*yx
    es = _euler(lagrangian, sigma, (t, x))
    ec = _euler(lagrangian, chi, (t, x))
    expected_s = sp.diff(b, sigma)*(
        it*sp.diff(chi, t)+ix*sp.diff(chi, x)
    )
    expected_c = -sp.diff(b*it, t)-sp.diff(b*ix, x)
    phase = _euler(lagrangian, phi, (t, x))
    expected_phase = (
        -sp.diff(f*r**2*sp.diff(phi, t), t)
        + sp.diff(h*r**2*sp.diff(phi, x), x)
    )
    curvature_work = (
        sp.diff(sigma, t)*expected_s
        - sp.diff(chi, t)*sp.diff(b, sigma)*(
            it*sp.diff(sigma, t)+ix*sp.diff(sigma, x)
        )
    )
    expected_work = ix*sp.diff(b, sigma)*(
        sp.diff(sigma, t)*sp.diff(chi, x)
        - sp.diff(chi, t)*sp.diff(sigma, x)
    )
    return {
        "sigma_residual": sp.simplify(es-expected_s),
        "chi_residual": sp.simplify(ec-expected_c),
        "phase_residual": sp.simplify(phase-expected_phase),
        "curvature_work_residual": sp.simplify(curvature_work-expected_work),
    }


def homogeneous_limit():
    """Вернуть последнюю временную поправку, включая переменный вес."""
    t = sp.Symbol("t", real=True)
    f, a, psi = [sp.Function(name)(t) for name in ("f", "a", "psi")]
    added = f*(a*psi*sp.diff(psi, t)+a*a*psi*psi/2)
    correction = _euler(added, psi, (t,))
    expected = (f*a*a-sp.diff(f*a, t))*psi
    return sp.simplify(correction-expected)


def static_spatial_effect():
    """Неподвижная пространственная поправка вообще не исчезает."""
    x = sp.Symbol("x", real=True)
    z, a, r0 = sp.symbols("Z a R0", nonzero=True, real=True)
    r = sp.Function("R")(x)
    added = -z*(r*a*sp.diff(r, x)+r*r*a*a/2)
    return sp.simplify(
        _euler(added, r, (x,)).subs(
            {r: r0, sp.diff(r, x): 0, sp.diff(r, x, 2): 0},
            simultaneous=True,
        ) + z*r0*a*a
    )


def invariant_connection_map():
    """Разложить реальный квадрат по прежним инвариантам класса."""
    z, r, alpha, beta, delta = sp.symbols("Z R alpha beta delta")
    th, rt = sp.symbols("theta rt")
    av = sp.Matrix(sp.symbols("a1:4"))
    ov = sp.Matrix(sp.symbols("o1:4"))
    rv = sp.Matrix(sp.symbols("r1:4"))
    metric_inverse = sp.diag(-1, 1, 1, 1)
    connection = sp.Matrix([alpha*th, *(beta*av+delta*ov)])
    derivative = sp.Matrix([rt, *rv])
    added = -z*r*(connection.T*metric_inverse*derivative)[0]
    added -= z*r*r*(connection.T*metric_inverse*connection)[0]/2
    ar, wr, aa, ww, aw = av.dot(rv), ov.dot(rv), av.dot(av), 2*ov.dot(ov), av.dot(ov)
    dr, er, etar = z*r*alpha, -z*r*beta, -z*r*delta
    reconstructed = (
        dr*th*rt+er*ar+etar*wr
        +dr**2*th**2/(2*z)-er**2*aa/(2*z)
        -etar**2*ww/(4*z)-er*etar*aw/z
    )
    return sp.expand(added-reconstructed)


def weak_vacuum_orders():
    """Регулярная амплитуда и Θ: новые члены начинаются с третьего порядка."""
    eps, z, r, dr, conn = sp.symbols("eps Z R dR A")
    added = z*((eps*dr+eps*r*eps*conn)**2-(eps*dr)**2)/2
    polynomial = sp.Poly(sp.expand(added), eps)
    return {
        "zero": polynomial.coeff_monomial(1),
        "linear": polynomial.coeff_monomial(eps),
        "quadratic": polynomial.coeff_monomial(eps**2),
        "cubic": polynomial.coeff_monomial(eps**3)-z*r*dr*conn,
    }


def dimensions():
    """Размерности коэффициентов — вектор степеней действия, длины и R."""
    z = sp.Matrix([1, -2, -2])
    amplitude = sp.Matrix([0, 0, 1])
    derivative = sp.Matrix([0, -1, 0])
    ci = sp.Matrix([1, -2, 0])
    density = sp.Matrix([1, -4, 0])
    return [
        z+2*(amplitude+derivative)-density,
        z+2*amplitude-ci,
        2*(z+amplitude)-z-ci,
    ]


def twist_gradient_boundary():
    """На постоянном фоне смешение Ω·∇R — граница, не новая волна."""
    x, y, z = sp.symbols("x y z", real=True)
    coordinates = (x, y, z)
    p = [sp.Function(name)(x,y,z) for name in ("px","py","pz")]
    omega = [
        -(sp.diff(p[2],y)-sp.diff(p[1],z))/2,
        -(sp.diff(p[0],z)-sp.diff(p[2],x))/2,
        -(sp.diff(p[1],x)-sp.diff(p[0],y))/2,
    ]
    return sp.expand(sum(sp.diff(a,q) for a,q in zip(omega,coordinates)))


def principal_symbol():
    """Смешанный символ: коэффициенты сохраняются свободными."""
    z, kappa, stiffness, lam, zeta, u = sp.symbols(
        "Z K G lam zeta u", real=True
    )
    ht = sp.Matrix([[z, z*lam], [z*lam, kappa+z*lam*lam]])
    hs = sp.Matrix([
        [z, z*zeta*lam], [z*zeta*lam, stiffness+z*zeta*zeta*lam*lam]
    ])
    expected = z*(
        kappa*u*u
        -(kappa+stiffness+z*lam*lam*(1-zeta)**2)*u+stiffness
    )
    poly = sp.expand((u*ht-hs).det())
    return {
        "determinant_residual": sp.expand(poly-expected),
        "at_one": sp.factor(poly.subs(u, 1)),
        "at_one_expected": -z*z*lam*lam*(1-zeta)**2,
        "time_determinant": sp.factor(ht.det()),
        "time_expected": z*kappa,
        "pullback_polynomial": sp.factor(poly.subs(zeta, 1)),
        "pullback_expected": z*(u-1)*(kappa*u-stiffness),
        "auxiliary_speed": sp.solve(poly.subs(kappa, 0), u)[0],
        "auxiliary_expected": stiffness/(
            stiffness+z*lam*lam*(1-zeta)**2
        ),
    }


def weak_scalar_absorption():
    """Не замораживая Θ, проверить потерю скорости R у квадрата αθn."""
    f, z, d, k = sp.symbols("F Z d k", nonzero=True, real=True)
    td, th, rr, h, rdot, amp = sp.symbols("td T r H Rdot amp")
    cs, ct = 4*f, -8*f/3+d*d/z
    ln = (cs*(td*td/4+rr*rr)+(ct-cs/3)*(td/sp.sqrt(2)+rr)**2)/2
    lr = f*(td*td/4+sp.sqrt(2)*td*rr+k*k*th*th/4+h*k*k*th/sp.sqrt(2))
    full = ln+lr+d*(td/sp.sqrt(2)+rr)*rdot
    full += z*(rdot*rdot-k*k*amp*amp)/2
    after_lapse = sp.simplify(full.subs({th: 0, td: 0}))
    rsol = sp.solve(sp.diff(after_lapse, rr), rr)[0]
    reduced = sp.simplify(after_lapse.subs(rr, rsol))
    return {
        "lapse_equation_residual": sp.simplify(
            sp.diff(full, h)-f*k*k*th/sp.sqrt(2)
        ),
        "reduced_kinetic": sp.diff(reduced, rdot, 2),
        "reduced_residual": sp.simplify(reduced+z*k*k*amp*amp/2),
    }


def transverse_acceleration_sign():
    """Квадрат βa даёт отрицательную поперечную инерцию на ca0=0."""
    z, r, beta, v, k, p, cw, f = sp.symbols(
        "Z R beta v k p cw F", real=True
    )
    lagrangian = -z*r*r*beta*beta*v*v/2+(cw-4*f)*k*k*p*p/4
    return sp.simplify(sp.diff(lagrangian, v, 2)+z*r*r*beta*beta)


def normalization_variation():
    """Прямая проверка нормировочной вариации на общем 2×2 блоке."""
    a, b, c, n0, n1 = sp.symbols("a b c n0 n1", real=True)
    da, db, dc, dn0, dn1 = sp.symbols("da db dc dn0 dn1", real=True)
    theta = sp.Matrix([[a, b], [b, c]])
    n = sp.Matrix([n0, n1])
    q = theta.inv()
    m = q*n
    norm = (n.T*q*n)[0]-1
    actual = sum(sp.diff(norm, x)*dx for x, dx in zip(
        (a,b,c,n0,n1), (da,db,dc,dn0,dn1)
    ))
    expected = 2*(m.T*sp.Matrix([dn0,dn1]))[0]
    expected -= (m.T*sp.Matrix([[da,db],[db,dc]])*m)[0]
    return sp.factor(actual-expected)


def energy_balance():
    """Тождество общего потока, включая оба Θ-источника."""
    t, x = sp.symbols("t x", real=True)
    fields = [sp.Function(name)(t,x) for name in ("R","sigma","chi","phi")]
    r, sigma, chi, phi = fields
    z, ks, gs, kc, gc = sp.symbols("Z Ks Gs Kc Gc")
    b = sp.Function("B")(sigma)
    yt = sp.diff(r,t)+r*b*sp.diff(chi,t)
    yx = sp.diff(r,x)+r*b*sp.diff(chi,x)
    lagrangian = z*(yt**2-yx**2+r*r*(
        sp.diff(phi,t)**2-sp.diff(phi,x)**2))/2
    lagrangian += (ks*sp.diff(sigma,t)**2-gs*sp.diff(sigma,x)**2)/2
    lagrangian += (kc*sp.diff(chi,t)**2-gc*sp.diff(chi,x)**2)/2
    energy = sum(
        sp.diff(lagrangian,sp.diff(q,t))*sp.diff(q,t) for q in fields
    )-lagrangian
    flux = sum(
        sp.diff(lagrangian,sp.diff(q,x))*sp.diff(q,t) for q in fields
    )
    residual = sp.diff(energy,t)+sp.diff(flux,x)+sum(
        _euler(lagrangian,q,(t,x))*sp.diff(q,t) for q in fields
    )
    return sp.expand(residual)
