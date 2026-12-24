"""Стационарная проверка переноса скалярной энергетической связи на волны Ψ."""

import sympy as sp

x, z = sp.symbols("x z", nonnegative=True)
a, b, chi, current = sp.symbols("a b chi J", real=True)
K, Y, B = sp.symbols("K Y B", positive=True)


def wave_stress():
    """Отношение следа напряжений к энергии свободной гармоники."""
    mu, ck = sp.symbols("mu ck", positive=True)
    kinetic = mu**2+ck**2
    energy = (kinetic+ck**2+mu**2)/2
    stress = (3*kinetic-ck**2-3*mu**2)/2
    return sp.factor(stress/energy), ck**2/kinetic


def exact_extension():
    """Интегрирующий множитель для f-1 из смешанной производной энергии."""
    t = sp.Symbol("t", positive=True)
    profile = sp.exp(sp.integrate(1/(t*(1+t)), t)).simplify()
    slope = -(1+z)
    root = sp.factor(1+slope*profile.subs(t, x))
    rate = root**2
    mixed = (1-z)*rate.subs(z, 0)**2+z*rate.subs(z, 1)**2
    return root, sp.factor(mixed-rate**2)


def bound_derivative(f):
    """Правая производная суммарного зазора по пробе, делённая на f."""
    rate = f**2
    gap = rate-f-x*(1+x)*rate.diff(x)/2
    slope = ((1+x)*(f-1)/x).diff(x)
    return sp.factor(gap/f), sp.factor(slope)


def stationary_trial(factor):
    """Стационарная ячейка с одной из двух поперечных компонент потока."""
    state = sp.Matrix([a, b, chi])
    sources = sp.Matrix([K, Y, current])
    energy = (K*(1-a)**2+Y*(1-a)**2*sp.sqrt(1-z+z*factor**2)
              + B*(2*a*b-b**2-chi**2/4)-chi*current)
    equations = sp.Matrix([energy.diff(q) for q in state])
    vacuum = dict.fromkeys([*state, *sources], 0)
    linear = -equations.jacobian(state).subs(vacuum).inv()*equations.jacobian(sources).subs(vacuum)
    response = sp.diag(2, 2, 1)*linear
    cold = sp.solve(equations.subs({Y: 0, current: 0}), list(state), dict=True)[0]
    total = sp.factor(energy.subs(cold).subs({current: 0, Y: 0}))
    light = energy.diff(Y).subs(z, 1).subs(cold).subs(K, B*x)
    return response, total, sp.simplify(light)


def curvature(light):
    deficit = sp.Symbol("d", real=True)
    law = light.subs(x, 1/sp.sqrt(1-deficit)-1)
    return [sp.diff(law, deficit, n).subs(deficit, 0)/sp.factorial(n) for n in range(3)]


def phase_clock():
    """Ход вдоль пакета относительно опорных фазовых часов."""
    s, r, mass, c, p = sp.symbols("s r M c p", positive=True)
    energy = sp.sqrt((s*mass)**2+(c*r*p)**2)
    speed = energy.diff(p)
    beta = speed/(c*r)
    rate = (energy-p*speed)/mass
    threshold = mass*sp.sqrt(1-s**2)/(c*r)
    return (sp.simplify(rate**2-s**2*(1-beta**2)),
            sp.simplify(beta.subs(p, threshold)**2),
            sp.simplify(rate.subs(p, threshold)), s)


def reciprocal_clock(factor):
    """Варьировать обе связи при изменении покойного и светового источников."""
    y, s = sp.symbols("y s", positive=True)
    functional = (x+y*factor)*(1-a)**2+2*a*b-b**2
    equations = sp.Matrix([functional.diff(q) for q in (a, b)])
    cold = {a: 1-sp.sqrt(s), b: 1-sp.sqrt(s), x: 1/sp.sqrt(s)-1, y: 0}
    jacobian = equations.jacobian([a, b]).subs(cold)
    response = -jacobian.inv()*equations.jacobian([x, y]).subs(cold)
    ratio = sp.factor(response[0, 1]/response[0, 0])
    light = sp.factor(functional.diff(y).subs(cold))
    return s, light, ratio, sp.factor(s*ratio/light)


def finite_energy_ratio(factor, increment):
    """Два независимых решения при равных добавках H/B вокруг x=1."""
    import mpmath as mp

    with mp.workdps(45):
        target = mp.mpf("0.5")+mp.mpf(increment)
        f = sp.lambdify(b, factor, "mpmath")
        slope = sp.lambdify(b, factor.diff(b), "mpmath")

        def residuals(d, spatial, y):
            return (spatial-d*(1+y*f(spatial)),
                    1-d-spatial+y*d**2*slope(spatial)/2,
                    (1+y*f(spatial))*d**2+2*(1-d)*spatial-spatial**2-target)

        root, _, _ = mp.findroot(residuals, (0.5, 0.5, 0))
        cold_rate = (1-target)**2
        return float((root**2-mp.mpf("0.25"))/(cold_rate-mp.mpf("0.25")))


def moving_response():
    """Изменение источника при добавлении пакета и при вычитании его покоя."""
    s, mass, cp, r, ratio, t = sp.symbols("s M cp r L t", positive=True)
    energy = sp.sqrt((s*mass)**2+(cp*r)**2)
    derivative = energy.diff(s)+energy.diff(r)*ratio*r/s
    total = s*derivative/energy
    kinetic = s*(derivative-mass)/(energy-s*mass)

    def fixed_speed(expr):
        # t — отношение энергии покоя в опорной нормировке к энергии пакета.
        return sp.factor(expr.subs(cp, s*mass*sp.sqrt(1-t**2)/(r*t)).simplify())

    return ratio, t, fixed_speed(total), fixed_speed(kinetic)


def streams(beta, imbalance):
    """Продольная ось пучков поперечна направлению пространственной гармоники."""
    matrix = sp.Matrix([[1, 1, 0], [1, 0, 0], [0, 0, -1]])
    forward = sp.Matrix([1, beta**2, 2*beta])
    backward = sp.Matrix([1, beta**2, -2*beta])
    sources = ((1+imbalance)*forward+(1-imbalance)*backward)/2
    return (matrix*sources).applyfunc(sp.expand)


def cavity():
    """Послойный интеграл для единичной плотности добавки, без общего множителя."""
    radius, position, layer, w = sp.symbols("R r l w", positive=True)
    pressure = w/3
    tension = pressure*radius/2
    inside = sp.integrate(layer**2/position, (layer, 0, position))
    inside += sp.integrate(layer, (layer, position, radius))
    outside = sp.integrate(layer**2/position, (layer, 0, radius))
    wall = -2*tension*radius**2
    inner = ((1+3*pressure)*inside+wall/radius)/inside
    outer = ((1+3*pressure)*outside+wall/position)/outside
    return radius, position, w, sp.factor(inner), sp.factor(outer)


if __name__ == "__main__":
    root, gap = exact_extension()
    print("Корень частотного отношения", root, "расхождение", gap)
    for profile in ((1-b)**2, (1+b)**-2):
        matrix, total, light = stationary_trial(profile)
        print("Слабый отклик", matrix, "энергия", total)
        print("Свет", light, "при x=1", light.subs(x, 1), "коэффициенты", curvature(light))


def successive_rates(factor):
    """Два одинаковых относительных изменения покойной частоты."""
    _, _, light = stationary_trial(factor)
    s, q = sp.symbols("s q", positive=True)
    law = sp.factor(light.subs(x, 1/sp.sqrt(s)-1))
    step = sp.factor(law.subs(s, s*q)/law)
    defect = sp.factor(step/law.subs(s, q))
    return s, q, law, step, defect


def background_pair():
    """Нормированный смешанный отклик при изменении энергии связи."""
    weight, first, second, correction = sp.symbols("A w1 w2 L", real=True)
    potential = 2*a*b-b**2+correction*(a-b)**2
    matrix = sp.hessian(x*(1-a)**2+potential, (a, b))
    inverse = matrix.inv()
    left = sp.Matrix([1, weight*first])
    right = sp.Matrix([1, weight*second])
    result = sp.cancel(left.dot(inverse*right)/inverse[0, 0])
    target = 1+weight*(first+second)+(1-weight)*first*second/2
    return (weight, first, second, correction), result, target


def light_pair_direct(potential):
    """Вторая вариация по двум невзаимодействующим световым добавкам."""
    cold = {a: x/(1+x), b: x/(1+x)}
    matter = (1-a)**2
    light = matter*(1-b)**2
    fields = sp.Matrix([a, b])
    sources = sp.Matrix([matter, light])
    jacobian = sources.jacobian(fields).subs(cold)
    hessian = sp.hessian(x*matter+potential, (a, b)).subs(cold).applyfunc(sp.cancel)
    induced = -hessian.inv()*jacobian.T
    response = jacobian*induced
    norm = sp.diag(*[1/e.subs(cold) for e in sources])
    relative = norm*response*norm
    return (relative/relative[0, 0]).applyfunc(sp.cancel), sp.factor(hessian.det())


def component_difference(temporal, weight):
    """Относительная разность (a-b)/(1-a) при заданном следе напряжений."""
    denominator = 1+weight+sp.sqrt((1+weight)**2+2*weight*(2+weight)*temporal)
    return 2*weight*temporal/denominator


def mixture_solution(temporal, groups):
    """Группы заданы тройками (число, энергия покоя, c|p|), B=1."""
    from math import sqrt
    from scipy.optimize import brentq

    d = 1-temporal

    def matter(m):
        length = d*(1+m)
        energy, stress = 0., 0.
        for number, mass, cp in groups:
            momentum2 = cp**2*length**4
            local = sqrt(mass**2+momentum2)
            energy += number*local
            stress += number*momentum2/local
        return energy, stress/energy

    def residual(m):
        _, weight = matter(m)
        return m*(1+m)-weight*(temporal-m-m**2/2)

    m = brentq(residual, 0, 0.4, xtol=1e-15)
    energy, weight = matter(m)
    factor = (temporal-m-m*m/2)/(d*energy)
    return 1-d*(1+m), weight, factor
