"""Условные сокращения выбранного образца ОТО для математического сравнения.

Этот образец не выведен из оснований Θ–Ψ и не обязателен для её действия.
Известные решения уравнений ОТО, включая численные, обязательны как
количественный эталон до установленной границы применимости. Они вместе
с наблюдениями ограничивают неизвестное действие Θ–Ψ. Эти символьные
сокращения не заменяют проверку решений. Единицы c=1. Основания и ограничения записаны в конце актуального черновика.
Прежнее сферическое вакуумное решение используется из существующего вывода.
"""
import sympy as sp
from scripts.нелинейное_самодействие_тетты import isotropic_vacuum_solution


def isotropic_density():
    s, B, G, mu = sp.symbols('s B G mu', positive=True)
    ds, dB, Bt = sp.symbols('s_r B_r B_t', real=True)
    kinetic, gradient, amplitude = sp.symbols('T X P', nonnegative=True)
    metric = sp.diag(-s**2, B**2, B**2, B**2)
    measure = sp.sqrt(-metric.det())
    matter = -measure*(metric.inv()[0, 0]*kinetic
                       +metric.inv()[1, 1]*gradient+mu**2*amplitude)
    static = (4*ds*dB+2*s*dB**2/B)/(16*sp.pi*G)
    extrinsic_mixed = sp.eye(3)*Bt/(s*B)
    gravity_time = measure*(sp.trace(extrinsic_mixed**2)
                            -sp.trace(extrinsic_mixed)**2)/(16*sp.pi*G)
    return dict(s=s, B=B, G=G, mu=mu, ds=ds, dB=dB, Bt=Bt,
                kinetic=kinetic, gradient=gradient, amplitude=amplitude,
                matter=sp.simplify(matter), static=static,
                gravity_time=sp.simplify(gravity_time))


def independent_static_variables():
    data = isotropic_density()
    f, A = sp.symbols('f A', positive=True)
    df, dA = sp.symbols('f_r A_r', real=True)
    mapped = data['static'].subs({data['s']: A/f, data['B']: f**2,
                                  data['ds']: dA/f-A*df/f**2, data['dB']: 2*f*df})
    radius = sp.symbols('R', positive=True)
    ff, aa = sp.Function('f')(radius), sp.Function('A')(radius)
    radial = sp.simplify(mapped).subs({f: ff, A: aa, df: sp.diff(ff, radius),
                                       dA: sp.diff(aa, radius)})*radius**2
    equations = [sp.simplify(sp.diff(radial, field)-sp.diff(
        sp.diff(radial, sp.diff(field, radius)), radius)) for field in (ff, aa)]
    return dict(**data, f=f, A=A, df=df, dA=dA, mapped=sp.simplify(mapped),
                radius=radius, fields=(ff, aa), equations=equations)


def restriction_to_static_branch():
    data = isotropic_density()
    q, dq, qt = sp.symbols('q q_r q_t', real=True)
    # Только подстановка уже полученной внешней ветви, не связь при вариации.
    s, B = (1-q)/(1+q), (1+q)**2
    mapping = {data['s']: s, data['B']: B, data['ds']: sp.diff(s, q)*dq,
               data['dB']: sp.diff(B, q)*dq, data['Bt']: sp.diff(B, q)*qt}
    static = sp.factor(data['static'].subs(mapping))
    gravity_time = sp.factor(data['gravity_time'].subs(mapping))
    n = B/s
    old_positive_time = n**2*qt**2/(2*sp.pi*data['G'])
    return dict(q=q, dq=dq, qt=qt, G=data['G'], static=static,
                gravity_time=gravity_time, old_positive_time=old_positive_time,
                kinetic_ratio=sp.factor(gravity_time/old_positive_time))


def source_constraint():
    data = isotropic_density()
    source = sp.diff(data['matter'], data['s']).subs({data['s']: 1, data['B']: 1})
    u = sp.symbols('u', real=True)
    lapse = sp.symbols('N', positive=True)
    functional = sp.Function('S')
    variation = sp.diff(functional(sp.exp(-u)), u)
    return dict(**data, source=sp.simplify(source), u=u, lapse=lapse,
                reparametrized_variation=variation)


def positive_lapse_check():
    mass, radius = sp.symbols('m r', positive=True)
    shift = sp.sqrt(2*mass/radius)
    metric = sp.Matrix([[-1+shift**2, shift], [shift, 1]])
    speed = 1-shift
    tangent = sp.Matrix([1, speed])
    return dict(mass=mass, radius=radius, shift=shift, metric=metric,
                determinant=sp.factor(metric.det()), outward_speed=speed,
                null_residual=sp.simplify((tangent.T*metric*tangent)[0]),
                fixed_clock_rate_squared=1-shift**2)


def spherical_hamiltonian_constraint():
    """Сферическая гамильтонова связь и её внешний вакуумный профиль."""
    radius, scale = sp.symbols('r a', positive=True)
    areal = sp.Function('R')(radius)
    radial_scale = sp.Function('Lambda')(radius)
    momentum_areal = sp.Function('P_R')(radius)
    momentum_scale = sp.Function('P_Lambda')(radius)
    constraint = (
        -momentum_areal*momentum_scale/areal
        +radial_scale*momentum_scale**2/(2*areal**2)
        +areal*sp.diff(areal, radius, 2)/radial_scale
        -areal*sp.diff(areal, radius)*sp.diff(radial_scale, radius)
        /radial_scale**2
        +sp.diff(areal, radius)**2/(2*radial_scale)
        -radial_scale/2
    )
    f = 1+scale/radius
    exterior = {
        areal: radius*f**2,
        radial_scale: f**2,
        momentum_areal: 0,
        momentum_scale: 0,
    }
    residual = sp.factor(sp.simplify(constraint.subs(exterior).doit()))
    return dict(radius=radius, scale=scale, constraint=constraint,
                exterior=exterior, residual=residual)


def infinite_state_distance_condition():
    """Предельная кинетика темпа из общей скорости распространения."""
    s, c, gravitation = sp.symbols('s c G', positive=True)
    spatial = 4*c**4/(sp.pi*gravitation*(1+s)**4)
    refractive_index = 4/(s*(1+s)**2)
    temporal = sp.factor(spatial*refractive_index**2/c**2)
    leading = sp.limit(s**2*temporal, s, 0, dir='+')
    return dict(s=s, c=c, G=gravitation, spatial=spatial,
                refractive_index=refractive_index, temporal=temporal,
                leading=leading)


if __name__ == '__main__':
    result = restriction_to_static_branch()
    print('Статическая часть:', result['static'])
    print('Временная часть до решения связей:', result['gravity_time'])
    print('Отношение к прежней временной части:', result['kinetic_ratio'])
    print('Внешний темп:', isotropic_vacuum_solution()['rate'])
    print('Сферическая связь на внешнем профиле:',
          spherical_hamiltonian_constraint()['residual'])
    print('Предельный коэффициент s^2 A_s:',
          infinite_state_distance_condition()['leading'])
