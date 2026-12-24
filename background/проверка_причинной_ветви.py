"""Точные проверки исключаемой минимальной сферической ветви.

Единицы c=1. Это исследование пробного действия, не новые уравнения Θ–Ψ.
Начальные данные строятся из Ψ, затем решаются обе гравитационные связи.
Полная эволюция из слабых начальных данных здесь не вычисляется.
"""

import sympy as s


def radial_geometry():
    v, q, w, k = s.symbols("v q w k", real=True)
    theta = s.Matrix([[1+v**2, v], [v, 1]])
    n = s.Matrix([1, 0])
    g = theta-2*n*n.T
    m = theta.inv()*n
    direction = s.Matrix([1, q])
    return dict(v=v, theta=theta, n=n, g=g, m=m,
                null_polynomial=s.expand((direction.T*g*direction)[0]),
                principal=s.expand((s.Matrix([-w, k]).T*g.inv()
                                    *s.Matrix([-w, k]))[0]))


def arbitrary_lift():
    """Обратимая карта на нормированной области, без уравнений движения."""
    v = s.symbols("v", real=True)
    g = s.Matrix([[v*v-1, v], [v, 1]])
    u = s.Matrix([1, -v])
    n = -g*u
    theta = g+2*n*n.T
    return s.simplify(theta.inv()*n-u), s.simplify((n.T*theta.inv()*n)[0]-1)


def material_symbol():
    at, bt, ct, ax, bx, cx, z = s.symbols("at bt ct ax bx cx z")
    ht, hx = s.Matrix([[at, ct], [ct, bt]]), s.Matrix([[ax, cx], [cx, bx]])
    u = s.symbols("u")
    polynomial = s.expand((u*ht+hx).det())
    minimal = polynomial.subs({at:z, bt:z, ct:0, ax:-z, bx:-z, cx:0})
    return polynomial, s.factor(minimal)


def spherical_constraints():
    """Связи вычислены для плоского начального среза, K=(v',v/r,v/r)."""
    r, grav = s.symbols("r G", positive=True)
    v = s.Function("v")(r)
    mass = s.Function("M")(r)
    kr, kt = s.diff(v, r), v/r
    trace = kr+2*kt
    hamiltonian = s.expand(trace**2-kr**2-2*kt**2)
    momentum = s.simplify(s.diff(kr-trace, r)+2*(kr-kt)/r)
    mass_identity = s.simplify(hamiltonian-2*s.diff(r*v*v, r)/r**2)
    substituted = s.simplify(hamiltonian.subs(v, s.sqrt(2*grav*mass/r)).doit())
    return mass_identity, momentum, s.simplify(substituted-4*grav*s.diff(mass,r)/r**2)


def finite_source():
    """C³ профиль Ψ=i ε f, Π=p f при r<R; снаружи оба равны нулю.

    Все выражения внутри источника; внешняя масса равна mass(R).
    Положительная энергия включает градиент и произвольную массу μ.
    """
    r, radius, p, eps, mu, z, grav = s.symbols("r R p epsilon mu Z G", positive=True)
    f = (1-r*r/radius**2)**4
    density = z*((p*p+mu*mu*eps*eps)*f*f+eps*eps*s.diff(f,r)**2)/2
    mass = s.integrate(4*s.pi*r*r*density, r)
    mass = s.expand(mass-mass.subs(r,0))
    total = s.factor(mass.subs(r,radius))
    v2 = s.cancel(2*grav*mass/r)
    return dict(r=r, R=radius, p=p, eps=eps, mu=mu, z=z, G=grav,
                f=f, density=density, mass=mass, total=total, v2=v2,
                charge=s.factor(4*s.pi*z*eps*p*s.integrate(r*r*f*f,(r,0,radius))))


def compactness_family():
    """ε=0: профиль скорости для любой компактности a=2GM/R."""
    x, a = s.symbols("x a", positive=True)
    integral = s.integrate(x*x*(1-x*x)**8, (x,0,1))
    inside = s.integrate(x*x*(1-x*x)**8, x)/integral
    return x, a, integral, s.cancel(a*inside/x)


def mass_balance():
    """Сферическая масса из q^{ab}∂аr∂br; вне источника поток равен нулю."""
    r, grav, v, mass = s.symbols("r G v M", positive=True)
    g = s.Matrix([[v*v-1,v],[v,1]])
    charge = r*(1-g.inv()[1,1])/(2*grav)
    return s.simplify(charge.subs(v,s.sqrt(2*grav*mass/r))-mass)


def standard_energy_slice():
    """Смена среза во внешнем вакууме восстанавливает обычное убывание."""
    r, rg, grav, cut = s.symbols('r rg G cut',positive=True)
    v=s.sqrt(rg/r)
    hp=cut*v/(1-v*v)
    induced=s.factor(1+2*v*hp+(v*v-1)*hp*hp)
    expected=1+(2*cut-cut*cut)*v*v/(1-v*v)
    # Для h_ij=δ_ij+f(r) x_i x_j/r² поверхностный заряд равен rf/(2G).
    exterior=s.factor(induced.subs(cut,1))
    energy=s.limit(r*(exterior-1)/(2*grav),r,s.oo)
    return s.simplify(induced-expected), s.simplify(energy-rg/(2*grav))


def exterior_ray_primitive():
    """Первообразная dt/dr для исходящего луча, вне rg (c=1)."""
    r, rg = s.symbols("r rg", positive=True)
    primitive = r+2*s.sqrt(rg*r)+2*rg*s.log(s.sqrt(r)-s.sqrt(rg))
    return s.simplify(s.diff(primitive,r)-1/(1-s.sqrt(rg/r)))


def twist_first_variation():
    epsilon, coefficient = s.symbols("epsilon coefficient")
    omega, delta = s.symbols("omega delta")
    expression = coefficient*(omega+epsilon*delta)**2/2
    return s.diff(expression,epsilon).subs({epsilon:0,omega:0})


def reciprocal_sources():
    """Взаимность Θ–Ψ проверяется до решения связи, в радиальном блоке."""
    a, b, d, t, x = s.symbols("a b d t x")
    theta = s.Matrix([[a,b],[b,d]])
    n = s.Matrix([1,0])
    g = theta-2*n*n.T
    derivative = s.Matrix([t,x])
    lagrangian = -(derivative.T*g.inv()*derivative)[0]/2
    return s.simplify(s.diff(lagrangian,a,t)-s.diff(lagrangian,t,a))


def joint_minimal_symbol():
    """Независимая проверка линейной кривизны и материального гессиана.

    На локальном ортонормированном фоне строится полный символ δRic.
    Вычитаются члены гармонической координатной связи. Это не анализ
    несферических связей вихревого сектора.
    """
    eta=s.diag(-1,1,1,1)
    cov=s.Matrix(s.symbols('k0:4'))
    upper=eta*cov
    q=(cov.T*upper)[0]
    metric=s.zeros(4)
    for i in range(4):
        for j in range(i,4):
            metric[i,j]=metric[j,i]=s.Symbol(f'h{i}{j}')
    trace=s.trace(eta*metric)
    harmonic=metric*upper-cov*trace/2
    residual=s.zeros(4)
    for i in range(4):
        for j in range(4):
            ricci=(q*metric[i,j]+cov[i]*cov[j]*trace
                   -cov[i]*(metric*upper)[j]-cov[j]*(metric*upper)[i])/2
            residual[i,j]=s.expand(ricci+(cov[i]*harmonic[j]
                                        +cov[j]*harmonic[i])/2-q*metric[i,j]/2)
    derivatives=s.Matrix(s.symbols('d0:4'))
    lagrangian=-(derivatives.T*eta*derivatives)[0]/2
    matter=s.hessian(lagrangian,list(derivatives))
    return residual, s.expand((cov.T*matter*cov)[0]+q)
