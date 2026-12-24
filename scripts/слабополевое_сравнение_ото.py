"""Статическая граница для лагранжиана Θ–Ψ.

ОТО здесь используется только как набор проверенных наблюдаемых формул.
Геометрический смысл её переменных модели Θ–Ψ не приписывается.
"""
import sympy as sp


def exact_static_reduction():
    """Изотропное продолжение, совпадающее со статическим эталоном."""
    q, radius, mu = sp.symbols('q R mu', positive=True)
    field_u = sp.symbols('u', real=True)
    s = (1-q)/(1+q)
    d = (1+q)**-4
    u = -sp.log(s)
    x = -2*sp.log(1+q)
    x_of_u = 2*sp.log((1+sp.exp(-field_u))/2)
    d_of_u = ((1+sp.exp(-field_u))/2)**4
    refractive_index = sp.factor(1/(s*sp.sqrt(d)))
    return dict(
        q=q, radius=radius, mu=mu, field_u=field_u,
        s=s, d=d, u=u, x=x,
        x_of_u=x_of_u, d_of_u=d_of_u,
        refractive_index=refractive_index,
    )


def required_static_kinetic():
    """Коэффициент точного воспроизведения эталонной ветви в вакууме."""
    u, radius, scale = sp.symbols('u R a', positive=True)
    target_radius = scale/sp.tanh(u/2)
    u_r = sp.simplify(1/sp.diff(target_radius, u))
    u_rr = sp.simplify(sp.diff(u_r, u)*u_r)
    laplace = sp.simplify(u_rr+2*u_r/target_radius)
    ratio = sp.simplify(sp.trigsimp((laplace/u_r**2).rewrite(sp.exp)))
    coefficient = sp.sech(u/2)**4
    equation_ratio = sp.simplify(
        sp.trigsimp((-sp.diff(sp.log(coefficient), u)/2).rewrite(sp.exp)))
    residual = sp.simplify(sp.trigsimp(
        (laplace+sp.diff(sp.log(coefficient), u)*u_r**2/2)
        .rewrite(sp.exp)))
    return dict(
        u=u, radius=radius, scale=scale, target_radius=target_radius,
        u_r=u_r, laplace=laplace, ratio=ratio,
        coefficient=coefficient, equation_ratio=equation_ratio,
        residual=residual,
    )


def post_newtonian_packet_expansion():
    """Разложение пробного действия на точной статической ветви."""
    epsilon = sp.symbols('epsilon', positive=True)
    potential, speed_sq = sp.symbols('p v2', real=True)
    q = epsilon*potential/2
    s = (1-q)/(1+q)
    d = (1+q)**-4
    packet = -sp.sqrt(s**2-epsilon*speed_sq/d)
    dynamical = sp.expand(sp.series(packet+1, epsilon, 0, 3).removeO())
    expected = (
        epsilon*(potential+speed_sq/2)
        +epsilon**2*(speed_sq**2/8
                     +3*potential*speed_sq/2
                     -potential**2/2)
    )
    return dict(
        epsilon=epsilon, potential=potential, speed_sq=speed_sq,
        q=q, s=s, d=d, packet=packet,
        dynamical=dynamical, expected=expected,
    )


def static_observable_ratios(beta=1, gamma=1):
    """Отношения ведущих статических эффектов к эталонным значениям."""
    beta = sp.sympify(beta)
    gamma = sp.sympify(gamma)
    return dict(
        beta=beta,
        gamma=gamma,
        light_deflection=sp.simplify((1+gamma)/2),
        signal_delay=sp.simplify((1+gamma)/2),
        perihelion=sp.simplify((2+2*gamma-beta)/3),
        nordtvedt_static=sp.simplify(4*beta-gamma-3),
    )


def direct_static_effects():
    """Свет, задержка и свободное падение из показателей Θ–Ψ."""
    mu, impact, c = sp.symbols('mu b c', positive=True)
    line = sp.symbols('z', real=True)
    lower, upper = sp.symbols('z_1 z_2', real=True)
    radius = sp.sqrt(line**2+impact**2)
    refractive_excess = 2*mu/radius
    deflection = sp.simplify(-sp.integrate(
        sp.diff(refractive_excess, impact),
        (line, -sp.oo, sp.oo),
    ))
    delay = sp.simplify(sp.integrate(
        refractive_excess/c, (line, lower, upper)))
    mass, gradient_u = sp.symbols('m grad_u', positive=True)
    acceleration = sp.simplify(mass*c**2*gradient_u/mass)
    return dict(
        mu=mu, impact=impact, c=c, line=line,
        lower=lower, upper=upper, radius=radius,
        refractive_excess=refractive_excess,
        deflection=deflection, delay=delay,
        mass=mass, gradient_u=gradient_u, acceleration=acceleration,
    )


def nonperturbative_boundary_potential():
    """Барьер s→0, не меняющий степенные слабополевые порядки."""
    u, scale, threshold, s = sp.symbols(
        'u Lambda4 u_star s', positive=True)
    potential = 2*scale*(sp.cosh(u)-1)*sp.exp(-threshold**2/u**2)
    weak_limits = tuple(
        sp.limit(sp.diff(potential, u, order), u, 0, dir='+')
        for order in range(7)
    )
    strong_limit = sp.simplify(sp.limit(
        s*potential.subs(u, -sp.log(s)), s, 0, dir='+'))
    return dict(
        u=u, scale=scale, threshold=threshold, s=s,
        potential=potential, weak_limits=weak_limits,
        strong_limit=strong_limit,
    )


if __name__ == '__main__':
    reduction = exact_static_reduction()
    print('Показатель преломления:', reduction['refractive_index'])
    kinetic = required_static_kinetic()
    print('Обязательный коэффициент градиента:', kinetic['coefficient'])
    print('Остаток вакуумного уравнения:', kinetic['residual'])
