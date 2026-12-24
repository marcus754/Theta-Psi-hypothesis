"""Аналитические границы для сферического источника в L_loc при фиксированном Q.

Функции не строят решение уравнений. Они проверяют масштабную устойчивость
стационарной точки, конкурирующее семейство концентрации и длину пути к его
границе в кинетике комплексного Ψ.
"""
import sympy as sp


def uniform_dilation():
    """Изменение общего размера одного фиксированного набора профилей."""
    size = sp.Symbol('lambda', positive=True)
    charge, gradient, potential = sp.symbols('C G P', positive=True)
    energy = charge/size**3+gradient*size+potential*size**3
    virial_charge = sp.solve(sp.diff(energy, size).subs(size, 1), charge)[0]
    curvature = sp.simplify(sp.diff(energy, size, 2).subs(size, 1)
                            .subs(charge, virial_charge))
    return dict(size=size, charge=charge, gradient=gradient,
                potential=potential, energy=energy,
                virial_charge=virial_charge, curvature=curvature)


def concentrating_family():
    """Семейство R=ε⁻¹F(x/ε), s=ε² на ядре, Q фиксирован."""
    epsilon = sp.Symbol('epsilon', positive=True)
    minimum_rate = epsilon**2
    # Степени ε после интегрирования по трёхмерному объёму.
    orders = dict(charge=epsilon, matter_gradient=epsilon,
                  matter_quartic=epsilon, matter_mass=epsilon**3,
                  theta_gradient=epsilon*sp.log(epsilon)**2,
                  theta_potential=epsilon)
    upper_shape = sp.sqrt(minimum_rate)*(1+sp.log(minimum_rate)**2/4)
    return dict(epsilon=epsilon, minimum_rate=minimum_rate,
                orders=orders, upper_shape=upper_shape)


def charged_path_time():
    """Нижняя оценка времени внутри указанного семейства концентрации."""
    epsilon, initial, energy, inertia = sp.symbols(
        'epsilon epsilon_0 E C_R', positive=True)
    speed_bound = sp.sqrt(2*energy/inertia)*epsilon**sp.Rational(3, 2)
    elapsed_lower = sp.integrate(1/speed_bound, (epsilon, epsilon, initial))
    return dict(epsilon=epsilon, initial=initial, energy=energy,
                inertia=inertia, speed_bound=speed_bound,
                elapsed_lower=sp.simplify(elapsed_lower))


if __name__ == '__main__':
    print('Масштабная кривизна:', uniform_dilation()['curvature'])
    print('Верхний порядок энергии концентрации:',
          concentrating_family()['upper_shape'])
    print('Нижняя оценка времени:', charged_path_time()['elapsed_lower'])
