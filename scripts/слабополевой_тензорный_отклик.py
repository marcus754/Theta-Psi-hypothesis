"""Ограничения на тензор Θ из статического поля и поперечных волн."""
import sympy as sp


def weak_isotropic_response():
    """Первый порядок единой статической изотропной ветви."""
    gravitation, mass, c, radius, impact = sp.symbols(
        'G M c R b', positive=True)
    potential = gravitation*mass/(c**2*radius)
    u = potential
    x = -potential
    refractive_log = sp.expand(u-x)
    deflection = 4*gravitation*mass/(impact*c**2)
    normalization = c**2/(4*sp.pi*gravitation)
    return dict(
        gravitation=gravitation, mass=mass, c=c,
        radius=radius, impact=impact, potential=potential,
        u=u, x=x, refractive_log=refractive_log,
        deflection=deflection, normalization=normalization,
    )


def exact_isotropic_constraint():
    """Нелинейная связь хода процессов и изотропного преломления."""
    u = sp.symbols('u', real=True)
    s = sp.exp(-u)
    x = 2*sp.log((1+s)/2)
    d = sp.exp(2*x)
    return dict(
        u=u, s=s, x=x, d=d,
        vacuum_slope=sp.diff(x, u).subs(u, 0),
        vacuum_curvature=sp.diff(x, u, 2).subs(u, 0),
        series=sp.series(x, u, 0, 5),
    )


def rotational_tensor_form():
    """Проверка вращательной скалярности квадратичной формы одного Θ."""
    angle = sp.symbols('angle', real=True)
    a_trace, a_bar, a_vector = sp.symbols(
        'A_trace A_bar A_vector', positive=True)
    p_trace, q_trace = sp.symbols('p_trace q_trace', real=True)
    p = sp.symbols('p0:5', real=True)
    q = sp.symbols('q0:5', real=True)
    p_bar = sp.Matrix([
        [p[0], p[2], p[3]], [p[2], p[1], p[4]],
        [p[3], p[4], -p[0]-p[1]],
    ])
    q_bar = sp.Matrix([
        [q[0], q[2], q[3]], [q[2], q[1], q[4]],
        [q[3], q[4], -q[0]-q[1]],
    ])
    p_vector = sp.Matrix(sp.symbols('pv0:3', real=True))
    q_vector = sp.Matrix(sp.symbols('qv0:3', real=True))
    rotation = sp.Matrix([
        [sp.cos(angle), -sp.sin(angle), 0],
        [sp.sin(angle), sp.cos(angle), 0],
        [0, 0, 1],
    ])

    def product(left_bar, right_bar, left_vector, right_vector):
        return (
            a_trace*p_trace*q_trace
            +a_bar*sp.trace(left_bar*right_bar)
            +a_vector*left_vector.dot(right_vector)
        )

    original = product(p_bar, q_bar, p_vector, q_vector)
    rotated = product(
        rotation*p_bar*rotation.T,
        rotation*q_bar*rotation.T,
        rotation*p_vector,
        rotation*q_vector,
    )
    difference = sp.simplify(sp.trigsimp(sp.expand_trig(rotated-original)))
    return dict(original=original, rotated=rotated, difference=difference)


def transverse_tensor_wave():
    """Поперечная бесследовая волна единого симметричного Θ вдоль z."""
    h_xx, h_yy, h_zz, h_xy, h_xz, h_yz = sp.symbols(
        'h_xx h_yy h_zz h_xy h_xz h_yz', real=True)
    tensor = sp.Matrix([
        [h_xx, h_xy, h_xz],
        [h_xy, h_yy, h_yz],
        [h_xz, h_yz, h_zz],
    ])
    wave_direction = sp.Matrix([0, 0, 1])
    equations = list(tensor*wave_direction)+[sp.trace(tensor)]
    solved = sp.solve(
        equations, (h_xz, h_yz, h_zz, h_yy), dict=True)[0]
    reduced = sp.simplify(tensor.subs(solved))
    return dict(
        tensor=tensor, wave_direction=wave_direction,
        equations=equations, solved=solved, reduced=reduced,
        plus=h_xx, cross=h_xy,
    )


if __name__ == '__main__':
    response = weak_isotropic_response()
    print('Слабое изотропное преломление:', response['refractive_log'])
    constraint = exact_isotropic_constraint()
    print('Точная связь x(u):', constraint['x'])
    wave = transverse_tensor_wave()
    print('Поперечная тензорная волна:', wave['reduced'])
