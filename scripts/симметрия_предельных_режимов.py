"""Точные тождества предельной симметрии рабочего действия Θ–Ψ."""
import sympy as sp


def directional_cone():
    """Одно направление полного тензорного конуса."""
    s, c, w, d, k, omega = sp.symbols(
        's c w d k omega', positive=True)
    f = d+w**2
    covector = (omega/s+c*w*k)**2-c**2*f*k**2
    polynomial = omega**2+2*s*c*w*k*omega-s**2*c**2*d*k**2
    ray_velocity = s*c*(-w+sp.sqrt(f))
    ray_boundary = (ray_velocity+s*c*w)**2/f-s**2*c**2
    return dict(s=s, c=c, w=w, d=d, k=k, omega=omega, f=f,
                covector=covector, polynomial=polynomial,
                ray_velocity=ray_velocity, ray_boundary=ray_boundary)


def process_rate():
    """Общий темп процесса и аддитивная мера замедления."""
    u, rapidity_load, delta = sp.symbols(
        'u b delta', real=True)
    s = sp.exp(-u)
    gamma = sp.exp(rapidity_load)
    rate = s/gamma
    shifted = rate.subs({u: u+delta,
                         rapidity_load: rapidity_load-delta},
                        simultaneous=True)
    stopping_load = -sp.log(rate)
    return dict(u=u, rapidity_load=rapidity_load, delta=delta, s=s,
                gamma=gamma, rate=rate, shifted=shifted,
                stopping_load=stopping_load)


def particle_legendre_transform():
    """Гамильтониан пакета из его темпа в изотропном секторе."""
    mass, c, s, velocity = sp.symbols('m c s v', positive=True)
    rate = sp.sqrt(s**2-velocity**2/c**2)
    lagrangian = -mass*c**2*rate
    momentum = sp.diff(lagrangian, velocity)
    hamiltonian = sp.simplify(momentum*velocity-lagrangian)
    expected = mass*c**2*s**2/rate
    return dict(mass=mass, c=c, s=s, velocity=velocity, rate=rate,
                lagrangian=lagrangian, momentum=momentum,
                hamiltonian=hamiltonian, expected=expected)


def scalar_wall():
    """Минимальная чётная безмассовая экспоненциальная граница."""
    u = sp.symbols('u', real=True)
    s, scale = sp.symbols('s Lambda4', positive=True)
    potential = scale*(2*(sp.cosh(u)-1)-u**2)
    series = sp.series(potential, u, 0, 8)
    strong_limit = sp.limit(
        s*potential.subs(u, -sp.log(s)), s, 0, dir='+')
    a, b, quadratic = sp.symbols('a b q', real=True)
    family = a*sp.cosh(u)+b+quadratic*u**2
    vacuum = sp.expand(family.subs(u, 0))
    mass_term = sp.diff(family, u, 2).subs(u, 0)
    unique = sp.solve([vacuum, mass_term], [b, quadratic], dict=True)
    return dict(u=u, s=s, scale=scale, potential=potential,
                series=series, strong_limit=strong_limit,
                family=family, vacuum=vacuum, mass_term=mass_term,
                unique=unique)


def intrinsic_measure():
    """Переход от меры Θ к опорному времени."""
    n_theta, n_ref = sp.symbols('N_Theta N_ref', positive=True)
    q_eta, gradient, w, potential = sp.symbols(
        'q_eta gradient w U', real=True)
    a, c, d = sp.symbols('A c D', positive=True)
    local = n_theta*(a*((q_eta/n_theta-c*w*gradient)**2
                       -c**2*(d+w**2)*gradient**2)/2-potential)
    rate = n_theta/n_ref
    q_t = q_eta/n_ref
    gauge = n_ref*(a*(q_t**2/(2*rate)-c*q_t*w*gradient
                       -rate*c**2*d*gradient**2/2)-rate*potential)
    return dict(local=sp.expand(local), gauge=sp.expand(gauge),
                n_theta=n_theta, n_ref=n_ref, q_eta=q_eta,
                rate=rate, q_t=q_t)


def spatial_measure_source():
    """Дополнительный следовой источник от sqrt(det D)."""
    trace = sp.symbols('trace_X', real=True)
    minimal = sp.Integer(1)
    tensor_volume = sp.exp(trace)
    return dict(trace=trace, minimal=minimal,
                tensor_volume=tensor_volume)


if __name__ == '__main__':
    cone = directional_cone()
    print('Остаток границы луча:',
          sp.simplify(cone['ray_boundary']))
    wall = scalar_wall()
    print('Предел s V_Theta:', wall['strong_limit'])
