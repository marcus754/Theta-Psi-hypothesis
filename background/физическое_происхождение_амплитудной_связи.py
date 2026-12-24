"""Проверка смысла сравнительных величин и уже известных уравнений Θ–Ψ.

Новые действия и коэффициенты не вводятся. Контрольные фоны используются
для проверки выводимости утверждений, не объявляются совместными решениями.
"""

import sympy as sp


def relative_spatial_scale():
    """Сравнение двух форм инвариантно; смена самой опоры меняет σ."""
    a, b, c, l1, l2, l3, scale, t, w = sp.symbols(
        "a b c l1 l2 l3 scale t w", positive=True
    )
    reference = sp.diag(a, b, c)
    current = sp.diag(a*l1*l1, b*l2*l2, c*l3*l3)
    basis = sp.Matrix([[1,t,0], [0,2,w], [0,0,3]])
    ratio = current.det()/reference.det()
    transformed = (basis.T*current*basis).det()/(basis.T*reference*basis).det()
    changed_reference = current.det()/(scale**2*reference).det()
    sigma_shift = sp.expand_log(sp.log(changed_reference)/6, force=True)
    sigma_shift -= sp.expand_log(sp.log(ratio)/6, force=True)-sp.log(scale)
    return {
        "basis_residual": sp.factor(transformed-ratio),
        "reference_shift": sp.simplify(sigma_shift),
    }


def process_direction_comparison():
    """Процесс может двигаться при неизменной Θ-ориентации."""
    eta, mu = sp.symbols("eta mu", real=True)
    g = sp.diag(-1,1)
    k = sp.Matrix([mu*sp.cosh(eta), -mu*sp.sinh(eta)])
    velocity = sp.Matrix([sp.cosh(eta),sp.sinh(eta)])
    norm = sp.trigsimp((k.T*g*k)[0])
    return {
        "mass_shell": sp.simplify(norm+mu**2),
        "velocity_norm": sp.trigsimp((velocity.T*g*velocity)[0]+1),
        "gamma": velocity[0],
        "gamma_expected": sp.cosh(eta),
    }


def self_phase_axis():
    """Полная подстановка n[k] меняет тот же фазовый главный символ."""
    a, b, kt, kx, z, r = sp.symbols("a b kt kx Z R", positive=True)
    q = sp.diag(1/a**2,1/b**2)
    k = sp.Matrix([kt,kx])
    norm = (k.T*q*k)[0]
    n = k/sp.sqrt(norm)
    m = q*n
    inverse_g = q-2*m*m.T
    phase_lagrangian = -z*r*r*(k.T*inverse_g*k)[0]/2
    hessian = sp.hessian(sp.simplify(phase_lagrangian),(kt,kx))
    return {
        "normalization": sp.simplify((n.T*q*n)[0]-1),
        "phase_identity": sp.simplify((k.T*inverse_g*k)[0]+norm),
        "positive_symbol": sp.simplify(hessian-z*r*r*q),
    }


def phase_axis_variation():
    """Полная вариация нормированной фазовой оси включает Θ."""
    a, b, kt, kx = sp.symbols("a b kt kx", positive=True)
    da, db, dkt, dkx = sp.symbols("da db dkt dkx")
    coordinates, variations = (a,b,kt,kx),(da,db,dkt,dkx)
    q = sp.diag(1/a**2,1/b**2)
    k = sp.Matrix([kt,kx])
    h = (k.T*q*k)[0]
    dh = sum(sp.diff(h,v)*dv for v,dv in zip(coordinates,variations))
    qk = q*k
    expected_dh = 2*(qk.T*sp.Matrix([dkt,dkx]))[0]
    expected_dh -= (qk.T*sp.diag(2*a*da,2*b*db)*qk)[0]
    n = k/sp.sqrt(h)
    actual = n.jacobian(coordinates)*sp.Matrix(variations)
    expected = sp.Matrix([dkt,dkx])/sp.sqrt(h)-k*dh/(2*h**sp.Rational(3,2))
    return {
        "dh_residual": sp.simplify(dh-expected_dh),
        "dn_residual": sp.simplify(actual-expected),
    }


def process_velocity_variation():
    """Нормировка U сохраняется только при учёте изменения g и k."""
    n, l, kt, kx = sp.symbols("N L kt kx", positive=True)
    dn, dl, dkt, dkx = sp.symbols("dN dL dkt dkx")
    coordinates, variations = (n,l,kt,kx),(dn,dl,dkt,dkx)
    g = sp.diag(-n*n,l*l)
    gi = g.inv()
    k = sp.Matrix([kt,kx])
    omega = sp.sqrt(-(k.T*gi*k)[0])
    u = -gi*k/omega
    actual = u.jacobian(coordinates)*sp.Matrix(variations)
    dg = sp.diag(-2*n*dn,2*l*dl)
    dgi = -gi*dg*gi
    dk = sp.Matrix([dkt,dkx])
    dw = -((k.T*dgi*k)[0]+2*(k.T*gi*dk)[0])/(2*omega)
    expected = -(dgi*k+gi*dk)/omega+gi*k*dw/omega**2
    normalization = 2*(u.T*g*actual)[0]+(u.T*dg*u)[0]
    return {
        "variation_residual": sp.simplify(actual-expected),
        "norm_residual": sp.simplify(normalization),
    }


def fixed_causal_form_family():
    """Разные Θ,n имеют одинаковый g; минимальный Ψ их не различает."""
    eta = sp.Symbol("eta", real=True)
    g = sp.diag(-1,1)
    n = sp.Matrix([sp.cosh(eta),-sp.sinh(eta)])
    theta = g+2*n*n.T
    expected = sp.Matrix([
        [sp.cosh(2*eta),-sp.sinh(2*eta)],
        [-sp.sinh(2*eta),sp.cosh(2*eta)]
    ])
    simplify = lambda v: sp.simplify(sp.expand_trig(v).rewrite(sp.exp))
    q = expected.adjugate()
    return {
        "theta_residual": (theta-expected).applyfunc(simplify),
        "determinant": simplify(expected.det()-1),
        "normalization": simplify((n.T*q*n)[0]-1),
        "causal_residual": (expected-2*n*n.T-g).applyfunc(simplify),
        "eigen_plus": (
            expected*sp.Matrix([1,-1])-sp.exp(2*eta)*sp.Matrix([1,-1])
        ).applyfunc(simplify),
        "eigen_minus": (
            expected*sp.Matrix([1,1])-sp.exp(-2*eta)*sp.Matrix([1,1])
        ).applyfunc(simplify),
    }


def phase_flux_transport():
    """Амплитудный перенос получается из прежнего фазового тока без A."""
    t, x = sp.symbols("t x", real=True)
    r, w, measure, ut, ux = [
        sp.Function(name)(t,x) for name in ("R","omega","W","ut","ux")
    ]
    div_current = (
        sp.diff(measure*r*r*w*ut,t)+sp.diff(measure*r*r*w*ux,x)
    )/(measure*r*r*w)
    expected = (
        (sp.diff(measure*ut,t)+sp.diff(measure*ux,x))/measure
        +2*(ut*sp.diff(r,t)+ux*sp.diff(r,x))/r
        +(ut*sp.diff(w,t)+ux*sp.diff(w,x))/w
    )
    return sp.simplify(div_current-expected)


def circular_process_without_connection():
    """При одном меняющемся N амплитуда может остаться постоянной."""
    t = sp.Symbol("t",real=True)
    n = sp.Function("N")(t)
    r, phi = sp.Function("R")(t),sp.Function("phi")(t)
    z, l, mu, r0 = sp.symbols("Z L mu R0",positive=True)
    lagrangian = (
        z*l**3*(sp.diff(r,t)**2+r*r*sp.diff(phi,t)**2)/(2*n)
        -z*n*l**3*mu*mu*r*r/2
    )
    er = sp.diff(lagrangian,r)-sp.diff(sp.diff(lagrangian,sp.diff(r,t)),t)
    ephi = -sp.diff(sp.diff(lagrangian,sp.diff(phi,t)),t)
    rules = {
        r:r0, sp.diff(r,t):0,sp.diff(r,t,2):0,
        sp.diff(phi,t):n*mu,sp.diff(phi,t,2):sp.diff(n,t)*mu,
    }
    return {
        "amplitude_euler": sp.simplify(er.subs(rules,simultaneous=True)),
        "phase_euler": sp.simplify(ephi.subs(rules,simultaneous=True)),
    }


def amplitude_cycle_without_connection():
    """Динамическая память возможна у прежнего оператора при A=0."""
    t = sp.Symbol("t",real=True)
    w0,w1,r,z = sp.symbols("w0 w1 R Z",positive=True)
    psi = r*(sp.cos(w1*t)+sp.I*w0*sp.sin(w1*t)/w1)
    velocity = sp.diff(psi,t)
    charge = sp.simplify(sp.im(sp.conjugate(psi)*velocity))
    final_time = sp.pi/(2*w1)
    final_psi = sp.simplify(psi.subs(t,final_time))
    final_velocity = sp.simplify(velocity.subs(t,final_time))
    final_r2 = sp.simplify(sp.conjugate(final_psi)*final_psi)
    energy = z*(sp.conjugate(final_velocity)*final_velocity+w0*w0*final_r2)/2
    ratio = sp.simplify(energy/(z*w0*w0*r*r))
    return {
        "equation_residual": sp.simplify(sp.diff(psi,t,2)+w1*w1*psi),
        "charge_residual": sp.simplify(charge-w0*r*r),
        "energy_ratio_residual": sp.simplify(ratio-(w1*w1/w0**2+w0*w0/w1**2)/2),
        "numeric_energy_ratio": ratio.subs({w0:1,w1:sp.Rational(1,2)}),
        "numeric_amplitude_squared": sp.simplify((final_r2/r**2).subs(
            {w0:1,w1:sp.Rational(1,2)})),
        "numeric_phase_rate": sp.simplify((charge/final_r2).subs(
            {w0:1,w1:sp.Rational(1,2)})),
    }


def curvature_and_reparametrization():
    """Кривизна и интеграл математичны; компонент зависит от координаты."""
    sigma,chi,y = sp.symbols("sigma chi y",real=True)
    s0,s1,c0,c1 = sp.symbols("s0 s1 c0 c1",real=True)
    b = sp.Function("B")
    rectangle = sp.integrate(b(s1),(chi,c0,c1))
    rectangle += sp.integrate(b(s0),(chi,c1,c0))
    potential = sp.Function("F")(sigma,chi)
    asigma = -sp.diff(potential,sigma)
    achi = b(sigma)-sp.diff(potential,chi)
    curvature = sp.diff(achi,sigma)-sp.diff(asigma,chi)
    ay = b(sigma)*sp.exp(y)
    return {
        "rectangle_residual": sp.simplify(rectangle-(b(s1)-b(s0))*(c1-c0)),
        "rescaling_curvature": sp.simplify(curvature-sp.diff(b(sigma),sigma)),
        "coordinate_curvature": sp.simplify(
            sp.diff(ay,sigma)-sp.diff(b(sigma),sigma)*sp.exp(y)),
    }


def actual_amplitude_transport():
    """Сама старая связь не налагает условие параллельного переноса."""
    r, dr, dchi, n, z, b = sp.symbols("R dR dchi N Z B",nonzero=True)
    old_kinetic = z*(dr+r*b*dchi)**2/(2*n)
    p = sp.diff(old_kinetic,dr)
    return sp.simplify(dr/r-(n*p/(z*r)-b*dchi))


def normalized_mode_connection():
    """Нормированная мода одной Ψ даёт мнимую, не вещественную связь."""
    q, chi = sp.symbols("q chi",real=True)
    # Это коэффициенты пространственных мод, не новые поля в точке.
    u = sp.Matrix([sp.cos(q),sp.exp(sp.I*chi)*sp.sin(q)])
    aq = (sp.conjugate(u).T*u.diff(q))[0]
    ac = (sp.conjugate(u).T*u.diff(chi))[0]
    curvature = sp.diff(ac,q)-sp.diff(aq,chi)
    h = sp.exp(q*chi)
    exact_q,exact_c = sp.diff(sp.log(h),q)/2,sp.diff(sp.log(h),chi)/2
    return {
        "norm": sp.trigsimp((sp.conjugate(u).T*u)[0]-1),
        "real_q": sp.simplify(sp.re(aq)),
        "real_chi": sp.simplify(sp.re(ac)),
        "imaginary_curvature": sp.simplify(
            curvature-2*sp.I*sp.sin(q)*sp.cos(q)),
        "real_exact_curvature": sp.simplify(sp.diff(exact_c,q)-sp.diff(exact_q,chi)),
    }
