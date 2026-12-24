"""Проверки тождеств и сокращений прежнего двухпроизводного класса Θ–Ψ.

Коэффициенты не назначаются физическими законами. Производные по метке
используются для проверки действия и его перепараметризации.
"""

import sympy as s


def odd_divergence():
    """Тензорное тождество в нормальном базисе Θ, при n=e0."""
    nder = s.zeros(4)
    for a in range(4):
        for i in range(1, 4):
            nder[a, i] = s.Symbol(f"N{a}{i}")
    omega = s.Matrix([
        sum(s.LeviCivita(a, 0, c, d)*nder[c, d]
            for c in range(4) for d in range(4))/2
        for a in range(4)
    ])
    divergence = sum(
        s.LeviCivita(a, b, c, d)*nder[a, b]*nder[c, d]/2
        for a in range(4) for b in range(4)
        for c in range(4) for d in range(4)
    )
    acceleration = s.Matrix([0, *[nder[0, i] for i in range(1, 4)]])
    return s.expand(divergence+2*omega.dot(acceleration))


def weighted_odd_variation():
    """Проверка равенства вариаций по n и R, включая зависимый коэффициент."""
    x, y, z, t = s.symbols("x y z t", real=True)
    coordinates = (t, x, y, z)
    # Прямой нормированный ковектор; Θ=I. Не ограничиваем n до вариации:
    # тождество применяем после явного решения нормы.
    v = s.Matrix([1, x+t, y+2*z, z+t])
    n = v/s.sqrt(v.dot(v))
    omega = s.Matrix([
        sum(s.LeviCivita(a, b, c, d)*n[b]*s.diff(n[d], coordinates[c])/2
            for b in range(4) for c in range(4) for d in range(4))
        for a in range(4)
    ])
    a = s.Matrix([sum(n[b]*s.diff(n[c], coordinates[b])
                     for b in range(4)) for c in range(4)])
    r = 2+t+x*y
    f = r*r+3*r
    divergence = sum(s.diff(f*omega[i], coordinates[i]) for i in range(4))
    remainder = f*omega.dot(a)-(2*r+3)*sum(
        omega[i]*s.diff(r, coordinates[i]) for i in range(4))/2
    return s.simplify(remainder+divergence/2)


def phase_redefinition():
    """Полная квадратичная форма и все фазовые смешения."""
    names = "At As Bt Bs Ct Cs dr dk er ek ell nu hr hk theta ap op"
    at, az, bt, bz, ct, cz, dr, dk, er, ek, ell, nu, hr, hk, th, ap, op = s.symbols(names)
    rt, rx, kt, kx, f = s.symbols("rt rx kt kx f")
    original = (at*rt**2+az*rx**2+bt*kt**2+bz*kx**2)/2
    original += ct*rt*kt+cz*rx*kx+th*(dr*rt+dk*kt)
    original += ap*(er*rx+ek*kx)+ell*th+nu*kt+op*(hr*rx+hk*kx)
    actual = s.expand(original.subs({kt: kt-f*rt, kx: kx-f*rx}))
    expected = ((at-2*ct*f+bt*f*f)*rt**2
                +(az-2*cz*f+bz*f*f)*rx**2+bt*kt**2+bz*kx**2)/2
    expected += (ct-bt*f)*rt*kt+(cz-bz*f)*rx*kx
    expected += th*((dr-dk*f)*rt+dk*kt)
    expected += ap*((er-ek*f)*rx+ek*kx)+ell*th+nu*kt-nu*f*rt
    expected += op*((hr-hk*f)*rx+hk*kx)
    return {
        "quadratic_residual": s.expand(actual-expected),
        "spatial_obstruction": s.factor((cz-bz*f).subs(f, ct/bt)),
        "obstruction_expected": (cz*bt-bz*ct)/bt,
        "temporal_schur": s.factor((at-2*ct*f+bt*f*f).subs(f, ct/bt)),
        "schur_expected": at-ct*ct/bt,
    }


def phase_redefinition_boundary():
    """Линейный фазовый член сдвигает ell, а не просто исчезает."""
    t = s.Symbol("t", real=True)
    r, l, n = (s.Function(a)(t) for a in ("R", "L", "N"))
    # nu=R², f'=R: G'=nu f'=R³.
    g = r**4/4
    old = -l**3*r**3*s.diff(r, t)
    new = 3*g*l**2*s.diff(l, t)
    return s.simplify(old-new+s.diff(l**3*g, t))


def homogeneous_geometry():
    """Кривизна Θ вычисляется по всем компонентам, затем снимается граница."""
    t = s.Symbol("t", real=True)
    n, l, r = (s.Function(a)(t) for a in ("N", "L", "R"))
    theta = s.diag(n*n, l*l, l*l, l*l)
    q = theta.inv()

    def derivative(expr, i):
        return s.diff(expr, t) if i == 0 else s.S.Zero

    gamma = [[[sum(q[a, d]*(derivative(theta[d, c], b)
                               + derivative(theta[d, b], c)
                               - derivative(theta[b, c], d))/2
                       for d in range(4))
               for c in range(4)] for b in range(4)] for a in range(4)]
    ricci = s.zeros(4)
    for a in range(4):
        for b in range(4):
            ricci[a, b] = s.simplify(sum(
                derivative(gamma[c][a][b], c)
                - derivative(gamma[c][a][c], b)
                + sum(gamma[c][c][d]*gamma[d][a][b]
                      - gamma[c][b][d]*gamma[d][a][c] for d in range(4))
                for c in range(4)))
    scalar = s.simplify(s.trace(q*ricci))
    expected = -6*(s.diff(l, t, 2)/(n*n*l)
                   + s.diff(l, t)**2/(n*n*l*l)
                   - s.diff(l, t)*s.diff(n, t)/(n**3*l))
    f = s.Function("F")(r)
    density = n*l**3*f*scalar
    boundary = -6*f*l*l*s.diff(l, t)/n
    reduced = 6*f*l*s.diff(l, t)**2/n
    reduced += 6*s.diff(f, r)*l*l*s.diff(l, t)*s.diff(r, t)/n
    ncov = s.Matrix([n, 0, 0, 0])
    nab = s.Matrix(4, 4, lambda a, b:
                   derivative(ncov[b], a)
                   - sum(gamma[c][a][b]*ncov[c] for c in range(4)))
    expansion = s.simplify(s.trace(q*nab))
    return {
        "curvature_residual": s.simplify(scalar-expected),
        "boundary_residual": s.simplify(density-reduced-s.diff(boundary, t)),
        "expansion_residual": s.simplify(expansion-3*s.diff(l, t)/(n*l)),
    }


def homogeneous_hessian():
    """Точный гессиан трёх конфигурационных скоростей."""
    f, fr, ct, ar, br, cr, dr, dk = s.symbols("F FR ct At Bt Ct dr dk")
    aa, bb, cc = 12*f+9*ct, 6*fr+3*dr, 3*dk
    matrix = s.Matrix([[aa, bb, cc], [bb, ar, cr], [cc, cr, br]])
    determinant = aa*(ar*br-cr**2)-bb**2*br+2*bb*cc*cr-cc**2*ar
    return matrix, s.factor(matrix.det()-determinant)


def homogeneous_legendre():
    """Преобразование Лежандра и энергетическая связь без новой шкалы."""
    n, volume = s.symbols("N V", positive=True)
    g = s.Matrix([[3, 1, 2], [1, 5, -1], [2, -1, 7]])
    vel = s.Matrix(s.symbols("v0:3"))
    aa = s.Matrix(s.symbols("a0:3"))
    pp = s.Matrix(s.symbols("p0:3"))
    potential = s.Symbol("U")
    lag = volume*((vel.T*g*vel)[0]/(2*n)+aa.dot(vel)-n*potential)
    momenta = s.Matrix([s.diff(lag, v) for v in vel])
    solution = n*g.inv()*(pp/volume-aa)
    ham = s.expand(pp.dot(solution)-lag.subs(dict(zip(vel, solution))))
    expected = n*((pp-volume*aa).dot(g.inv()*(pp-volume*aa))/(2*volume)
                  + volume*potential)
    return {
        "momenta_residual": s.simplify(momenta-volume*(g*vel/n+aa)),
        "hamiltonian_residual": s.simplify(ham-expected),
        "lapse_identity": s.simplify(
            s.diff(lag, n)+volume*((vel.T*g*vel)[0]/(2*n*n)+potential)),
    }


def homogeneous_noether():
    """Дифференциальное тождество перемаркировки и фазовый заряд."""
    t = s.Symbol("t", real=True)
    n, z, r, p = (s.Function(a)(t) for a in ("N", "z", "R", "phi"))
    zz, rr, pp = s.diff(z, t), s.diff(r, t), s.diff(p, t)
    # Не минимальная подстановка: содержит смешение фазы и линейные члены.
    lag = s.exp(3*z)*((3*zz**2+(2+r*r)*rr**2+r*r*pp**2
                       +2*r*zz*rr+4*r*r*zz*pp+2*r**3*rr*pp)/(2*n)
                      +3*r*r*zz+r*r*pp-n*(r*r+r**4))
    fields = (z, r, p)
    euler = [s.diff(lag, field)-s.diff(s.diff(lag, s.diff(field, t)), t)
             for field in fields]
    en = s.diff(lag, n)
    identity = sum(eq*s.diff(field, t) for eq, field in zip(euler, fields))
    identity -= n*s.diff(en, t)
    charge = s.diff(lag, pp)
    return {
        "reparametrization_residual": s.simplify(identity),
        "charge_residual": s.simplify(euler[2]+s.diff(charge, t)),
    }


def matter_characteristics():
    """Материальные конусы и препятствие общему g-конусу."""
    at, az, bt, bz, ct, cz, u = s.symbols("At As Bt Bs Ct Cs u")
    temporal = s.Matrix([[at, ct], [ct, bt]])
    spatial = s.Matrix([[az, cz], [cz, bz]])
    det = s.expand((u*temporal+spatial).det())
    expected = ((at*bt-ct*ct)*u*u
                +(at*bz+az*bt-2*ct*cz)*u+az*bz-cz*cz)
    return {
        "determinant_residual": s.expand(det-expected),
        "minimal": s.factor(det.subs({at: 1, az: -1, bt: 2,
                                     bz: -2, ct: 0, cz: 0})),
    }


def gravity_auxiliary_reduction():
    """Независимая проверка прежних скоростей из нерешённых квадратичных блоков."""
    f, ca, ct, cs, cw, k = s.symbols("F ca ct cs cw k", nonzero=True)
    v, x, aux = s.symbols("v x aux")
    lv = ca*v*v/2+cs*(aux+k*x/2)**2+cw*k*k*x*x/4-2*f*aux**2
    auxv = s.solve(s.diff(lv, aux), aux)[0]
    reduced_v = s.factor(lv.subs(aux, auxv))
    vv = (2*f*cs/(cs-2*f)-cw)/(2*ca)
    h, trace, tracedot, auxs = s.symbols("H T Tdot rs")
    ls = (cs*(tracedot**2/4+auxs**2)
          +(ct-cs/3)*(tracedot/s.sqrt(2)+auxs)**2)/2
    ls += f*(tracedot**2/4+s.sqrt(2)*tracedot*auxs
             + k*k*trace*trace/4+h*k*k*trace/s.sqrt(2))
    ls += ca*k*k*h*h/8
    sols = s.solve([s.diff(ls, h), s.diff(ls, auxs)], (h, auxs))
    reduced_s = s.factor(ls.subs(sols))
    aa = 3*(cs-2*f)*(3*ct+4*f)/(4*(3*ct+2*cs))
    bb = f*(4*f-ca)/(2*ca)
    return {
        "vector_residual": s.factor(reduced_v-ca*(v*v-vv*k*k*x*x)/2),
        "scalar_residual": s.factor(reduced_s-(aa*tracedot**2-bb*k*k*trace**2)/2),
    }


def numerical_spectra():
    """Два различимых представителя; сильная центральная граница не проверена."""
    samples = ((1, 2, -6, 6, 1), (1, 2, -6, 8, 1))
    result = []
    for f, ca, ct, cs, cw in samples:
        f, ca, ct, cs, cw = map(s.Rational, (f, ca, ct, cs, cw))
        vt = 2*f/(cs-2*f)
        vv = (2*f*cs/(cs-2*f)-cw)/(2*ca)
        aa = 3*(cs-2*f)*(3*ct+4*f)/(4*(3*ct+2*cs))
        bb = f*(4*f-ca)/(2*ca)
        result.append((vt, vv, bb/aa, aa, bb))
    return result


def momentum_tensor():
    """Явный M^{ab} проверяется по всем допустимым производным N."""
    entries = s.symbols("n0:12")
    nn = s.zeros(4)
    for a in range(4):
        for i in range(1, 4):
            nn[a, i] = entries[3*a+i-1]
    acc = s.Matrix([nn[0, i] for i in range(1, 4)])
    bb = nn[1:4, 1:4]
    expansion = s.trace(bb)
    shear = (bb+bb.T)/2-expansion*s.eye(3)/3
    twist = (bb-bb.T)/2
    omega = s.Matrix([sum(s.LeviCivita(i, 0, c, d)*nn[c, d]
                          for c in range(4) for d in range(4))/2
                      for i in range(1, 4)])
    ca, ct, cs, cw, dr, dk, er, ek, ell, hr, hk, rt, kt = s.symbols(
        "ca ct cs cw dr dk er ek ell hr hk rt kt")
    rr, kk = s.Matrix(s.symbols("r1:4")), s.Matrix(s.symbols("k1:4"))
    lag = (ca*acc.dot(acc)+ct*expansion**2
           + cs*s.trace(shear.T*shear)+cw*s.trace(twist.T*twist))/2
    lag += expansion*(dr*rt+dk*kt+ell)+acc.dot(er*rr+ek*kk)
    lag += omega.dot(hr*rr+hk*kk)
    residuals = []
    for a in range(4):
        for i in range(1, 4):
            predicted = s.S.Zero
            if a == 0:
                predicted += ca*acc[i-1]+er*rr[i-1]+ek*kk[i-1]
            else:
                predicted += cs*shear[a-1, i-1]+cw*twist[a-1, i-1]
                if a == i:
                    predicted += ct*expansion+dr*rt+dk*kt+ell
            predicted += sum((hr*rr[j-1]+hk*kk[j-1])
                             *s.LeviCivita(j, 0, a, i)/2 for j in range(1, 4))
            residuals.append(s.expand(s.diff(lag, nn[a, i])-predicted))
    return residuals


def vacuum_phase_linear_term():
    """U(1) допускает линейную производную; сопряжение её меняет."""
    t = s.Symbol("t", real=True)
    x, y = s.Function("x")(t), s.Function("y")(t)
    ft, nu, mass, omega = s.symbols("ft nu M2 omega", real=True)
    lag = ft*(s.diff(x, t)**2+s.diff(y, t)**2)/2
    lag += nu*(x*s.diff(y, t)-y*s.diff(x, t))-mass*(x*x+y*y)/2
    ex = s.diff(s.diff(lag, s.diff(x, t)), t)-s.diff(lag, x)
    ey = s.diff(s.diff(lag, s.diff(y, t)), t)-s.diff(lag, y)
    combined = ex+s.I*ey
    expected = ft*s.diff(x+s.I*y, t, 2)+2*s.I*nu*s.diff(x+s.I*y, t)
    expected += mass*(x+s.I*y)
    wave = s.exp(-s.I*omega*t)
    dispersion = ft*s.diff(wave, t, 2)+2*s.I*nu*s.diff(wave, t)+mass*wave
    return {
        "equation_residual": s.expand(combined-expected),
        "frequency_residual": s.simplify(
            dispersion/wave-(-ft*omega**2+2*nu*omega+mass)),
    }


def twist_square():
    """Норма поперечного псевдовектора не новый квадратичный инвариант."""
    x, y, z = s.symbols("x y z")
    twist = s.Matrix([[0, x, y], [-x, 0, z], [-y, -z, 0]])
    omega = s.Matrix([-z, y, -x])
    return s.expand(omega.dot(omega)-s.trace(twist.T*twist)/2)


def static_source_sign():
    """Знак источника и комбинация Ньютонова предела из вариации."""
    x = s.Symbol("x", real=True)
    u, v = s.Function("u")(x), s.Function("v")(x)
    f, ca, energy = s.symbols("F ca E")
    lag = (2*f*s.diff(v, x)**2-4*f*s.diff(u, x)*s.diff(v, x)
           + ca*s.diff(u, x)**2/2+u*energy)
    eu = s.diff(lag, u)-s.diff(s.diff(lag, s.diff(u, x)), x)
    ev = s.diff(lag, v)-s.diff(s.diff(lag, s.diff(v, x)), x)
    return {
        "spatial_equation": s.simplify(ev+4*f*s.diff(v-u, x, 2)),
        "poisson_equation": s.simplify(
            eu.subs(v, u)-(4*f-ca)*s.diff(u, x, 2)-energy),
    }


def vacuum_kinetic_hessian():
    """Ранг полного вакуумного гессиана и нормировка обеих тензорных мод."""
    f, ca, ct, cs, z = s.symbols("F ca ct cs Z", nonzero=True)
    components = s.symbols("q0:10")
    pi = s.Matrix(s.symbols("pi0:3"))
    psi = s.Matrix(s.symbols("psi0:2"))
    q = s.zeros(4)
    pos = 0
    for a in range(4):
        for b in range(a, 4):
            q[a, b] = q[b, a] = components[pos]
            pos += 1
    trace = s.trace(q)
    curvature = f*(-s.trace(q*q)+trace*trace
                   + 2*sum(q[0, a]**2 for a in range(4))-2*q[0, 0]*trace)/4
    spatial = q[1:4, 1:4]
    lag = curvature+ca*pi.dot(pi)/2+z*psi.dot(psi)/2
    lag += ct*s.trace(spatial)**2/8
    lag += cs*(s.trace(spatial*spatial)-s.trace(spatial)**2/3)/8
    velocities = (*components, *pi, *psi)
    hessian = s.hessian(lag, velocities)
    null_indices = (0, 1, 2, 3)
    hp, hx, kp, kx = s.symbols("hp hx kp kx")
    tt = {q[0, a]: 0 for a in range(4)}
    tt.update({q[1, 1]: hp, q[2, 2]: -hp, q[3, 3]: 0,
               q[1, 2]: hx, q[1, 3]: 0, q[2, 3]: 0})
    tensor = curvature.subs(tt)+cs*(hp*hp+hx*hx)/4
    tensor -= f*(kp*kp+kx*kx)/2
    expected = (cs-2*f)*(hp*hp+hx*hx)/4-f*(kp*kp+kx*kx)/2
    return {
        "null_rows": hessian[list(null_indices), :],
        "rank": hessian.subs({f: 1, ca: 2, ct: -6, cs: 6, z: 1}).rank(),
        "tensor_residual": s.expand(tensor-expected),
    }
