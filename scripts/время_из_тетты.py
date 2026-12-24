"""Реляционная запись временного сектора L_loc для изолированного источника."""
import sympy as sp


def relational_quantities():
    """Метка η не наблюдаема; t задаётся опорным состоянием самой Θ."""
    local, reference, jacobian = sp.symbols(
        'N_Theta N_Theta_reference J', positive=True)
    field_label, gradient, flow, c, spatial, potential = sp.symbols(
        'q_eta q_gradient w c D W', real=True)
    relative_rate = local/reference
    field_t = field_label/reference
    theta_derivative = field_t/relative_rate-c*flow*gradient
    compact = relative_rate*(theta_derivative**2/2
                             -c**2*(spatial+flow**2)*gradient**2/2
                             -potential)
    expanded = (field_t**2/(2*relative_rate)-c*field_t*flow*gradient
                -relative_rate*c**2*spatial*gradient**2/2
                -relative_rate*potential)
    label_density = (field_label**2/(2*local)
                     -c*field_label*flow*gradient
                     -local*c**2*spatial*gradient**2/2-local*potential)
    transformed = dict(local=local/jacobian,
                       reference=reference/jacobian,
                       field_label=field_label/jacobian)
    return dict(local=local, reference=reference, jacobian=jacobian,
                field_label=field_label, gradient=gradient, flow=flow,
                c=c, spatial=spatial, potential=potential,
                relative_rate=relative_rate,
                field_t=field_t, theta_derivative=theta_derivative,
                compact=compact, expanded=expanded,
                label_density=label_density, transformed=transformed)


def bounded_local_evolution():
    """Связь локальной скорости процесса с часами удалённого наблюдателя."""
    rate, local_speed = sp.symbols('s v_local', positive=True)
    observer_speed = rate*local_speed
    return dict(rate=rate, local_speed=local_speed,
                observer_speed=observer_speed)


def source_clock_coefficients():
    """Изотропная запись связи: часы следуют из дисперсии комплексного Ψ.

    N — плотность относительно метки; отдельным физическим полем не объявляется.
    Zt, Zs, Z0 — ещё не определённые функции состояния Θ.
    """
    N, Zt, Zs, Z0, mu = sp.symbols('N Zt Zs Z0 mu', positive=True)
    derivative2, gradient2, amplitude2 = sp.symbols('P G R2', nonnegative=True)
    J, f = sp.symbols('J f', positive=True)
    density = Zt*derivative2/N-N*(Zs*gradient2+Z0*mu**2*amplitude2)
    frequency = N*mu*sp.sqrt(Z0/Zt)
    signal_speed = N*sp.sqrt(Zs/Zt)
    label_map = {N: N/J, derivative2: derivative2/J**2}
    split_map = {N: f*N, Zt: f*Zt, Zs: Zs/f, Z0: Z0/f}
    u = sp.symbols('u', real=True)
    weak_map = {N: 1-u, Zt: 1+3*u, Zs: 1+u, Z0: 1+3*u}
    return dict(N=N, Zt=Zt, Zs=Zs, Z0=Z0, mu=mu, density=density,
                derivative2=derivative2, gradient2=gradient2, amplitude2=amplitude2,
                frequency=frequency, signal_speed=signal_speed,
                label_map=label_map, split_map=split_map, J=J, u=u,
                weak_map=weak_map,
                source_N=sp.diff(density, N))


def fixed_charge_energy():
    """Однородная ячейка единичного объёма, постоянный фон Θ, Q>0.

    Минимизация по R при фиксированном фазовом заряде. Энергия относится
    к опорным фазовым часам, а не к произвольной метке λ.
    """
    N, Zt, Z0, mu, Q, R, reference = sp.symbols(
        'N Zt Z0 mu Q R reference', positive=True)
    phase_derivative = sp.symbols('phi_prime', real=True)
    lagrangian = Zt*R**2*phase_derivative**2/N-N*Z0*mu**2*R**2
    charge = sp.diff(lagrangian, phase_derivative)
    phase_solution = sp.solve(sp.Eq(charge, Q), phase_derivative)[0]
    hamiltonian = sp.simplify((Q*phase_derivative-lagrangian)
                             .subs(phase_derivative, phase_solution)/reference)
    amplitude2 = Q/(2*mu*sp.sqrt(Zt*Z0))
    energy_minimum = sp.simplify(hamiltonian.subs(R, sp.sqrt(amplitude2)))
    rate = N*sp.sqrt(Z0/Zt)/reference
    return dict(N=N, Zt=Zt, Z0=Z0, mu=mu, Q=Q, R=R,
                reference=reference, lagrangian=lagrangian, charge=charge,
                phase_solution=phase_solution, energy=hamiltonian,
                amplitude2=amplitude2, minimum=energy_minimum, rate=rate)


def exterior_asymptote():
    """Точная радиальная задержка на проверенном внешнем статическом эталоне.

    Самодействие и внутреннее решение источника этой функцией не назначаются.
    """
    from слабополевое_сравнение_ото import exact_static_reduction
    e = exact_static_reduction()
    a, epsilon, c = sp.symbols('a epsilon c', positive=True)
    n = sp.factor(e['refractive_index'].subs(e['q'], a/(a+epsilon)))
    speed = sp.factor(c/n)
    primitive = (a+epsilon+a**2/(a+epsilon)
                 +8*a*sp.log(epsilon/a)-4*a*sp.log(1+epsilon/a))/c
    return dict(a=a, epsilon=epsilon, c=c, n=n, speed=speed,
                primitive=primitive,
                near_speed=sp.limit(speed/epsilon,epsilon,0,dir='+'))


def collapsing_thin_shell():
    """Точный пылевой слой: удалённый и собственный пределы времени.

    Единицы G=c=1. m — масса покоя слоя, M — внешняя масса.
    Производная radius_tau отрицательна для сжатия.
    """
    radius, rest_mass, mass = sp.symbols('R m M', positive=True)
    redshift = 1-2*mass/radius
    speed_squared = (mass/rest_mass+rest_mass/(2*radius))**2-1
    inward_speed = -sp.sqrt(speed_squared)
    exterior_time_tau = sp.sqrt(speed_squared+redshift)/redshift
    interior_time_tau = sp.sqrt(1+speed_squared)
    surface_rate = sp.simplify(1/exterior_time_tau)
    interior_rate = sp.simplify(interior_time_tau/exterior_time_tau)
    radius_time = sp.simplify(inward_speed/exterior_time_tau)
    horizon = 2*mass
    return dict(
        radius=radius, rest_mass=rest_mass, mass=mass,
        redshift=redshift, speed_squared=sp.factor(speed_squared),
        inward_speed=inward_speed, exterior_time_tau=exterior_time_tau,
        interior_time_tau=interior_time_tau,
        surface_rate=surface_rate, interior_rate=interior_rate,
        radius_time=radius_time, horizon=horizon,
    )


def integrate_collapsing_shell(
    rest_mass=1.0, initial_radius=10.0, initial_speed=0.1,
    gaps=(1e-1, 1e-3, 1e-5),
):
    """Численно сравнить три времени точного падающего пылевого слоя."""
    import numpy as np
    from scipy.integrate import solve_ivp

    mass = rest_mass*(np.sqrt(1+initial_speed**2)
                      -rest_mass/(2*initial_radius))
    horizon = 2*mass

    def derivatives(radius, _):
        speed = -np.sqrt(
            (mass/rest_mass+rest_mass/(2*radius))**2-1
        )
        redshift = 1-horizon/radius
        exterior_time_tau = np.sqrt(speed**2+redshift)/redshift
        interior_time_tau = np.sqrt(1+speed**2)
        return [1/speed, exterior_time_tau/speed,
                interior_time_tau/speed]

    rows = []
    for gap in gaps:
        target = horizon+gap
        solution = solve_ivp(
            derivatives, (initial_radius, target), [0, 0, 0],
            rtol=1e-10, atol=1e-12,
        )
        proper_time, exterior_time, interior_time = solution.y[:, -1]
        speed = -np.sqrt(
            (mass/rest_mass+rest_mass/(2*target))**2-1
        )
        redshift = 1-horizon/target
        exterior_time_tau = np.sqrt(speed**2+redshift)/redshift
        rows.append(dict(
            gap=float(gap), proper_time=float(proper_time),
            exterior_time=float(exterior_time),
            interior_time=float(interior_time),
            surface_rate=float(1/exterior_time_tau),
            interior_rate=float(
                np.sqrt(1+speed**2)/exterior_time_tau
            ),
        ))
    return dict(mass=float(mass), horizon=float(horizon), rows=rows)


def static_thin_shell_support():
    """Плотность и давление статического слоя над пределом R=2M.

    Внутри плоская область, снаружи профиль Шварцшильда; G=c=1.
    """
    radius, mass = sp.symbols('R M', positive=True)
    redshift = 1-2*mass/radius
    root = sp.sqrt(redshift)
    surface_density = (1-root)/(4*sp.pi*radius)
    tangential_pressure = (
        (1-mass/radius)/root-1
    )/(8*sp.pi*radius)
    horizon = 2*mass
    pressure_leading = sp.limit(
        tangential_pressure*root, radius, horizon, dir='+'
    )
    return dict(
        radius=radius, mass=mass, redshift=redshift,
        surface_density=surface_density,
        tangential_pressure=tangential_pressure,
        horizon=horizon, pressure_leading=pressure_leading,
    )


def moving_surface_signal_factors():
    """Частоты входящего и исходящего света на падающей поверхности.

    speed — положительный модуль dR/dtau, F — внешний коэффициент хода.
    """
    redshift, speed = sp.symbols('F w', positive=True)
    root = sp.sqrt(speed**2+redshift)
    outgoing_frequency = sp.simplify(root-speed)
    incoming_frequency = sp.simplify(1/(root+speed))
    surface_rate = sp.simplify(redshift/root)
    outgoing_luminosity = sp.simplify(outgoing_frequency**2)
    incoming_luminosity = sp.simplify(incoming_frequency**2)
    outgoing_null_rate = sp.simplify((root+speed)/redshift)
    incoming_null_rate = sp.simplify((root-speed)/redshift)
    return dict(
        redshift=redshift, speed=speed, root=root,
        outgoing_frequency=outgoing_frequency,
        incoming_frequency=incoming_frequency,
        surface_rate=surface_rate,
        outgoing_luminosity=outgoing_luminosity,
        incoming_luminosity=incoming_luminosity,
        outgoing_null_rate=outgoing_null_rate,
        incoming_null_rate=incoming_null_rate,
    )


def ingoing_accretion_observables():
    """Сферическая аккреция в координате входящих лучей, G=c=1.

    Используется внешний эталон ОТО
    ds²=-F dv²+2 dv dr+r²dΩ², F=1-2M(v)/r.
    Это проверка наблюдаемой причинной структуры, а не действие Θ–Ψ.
    """
    radius, mass, mass_rate, speed = sp.symbols(
        'R M M_v w', positive=True)
    redshift = 1-2*mass/radius
    root = sp.sqrt(speed**2+redshift)
    advanced_rate = sp.simplify(1/(root+speed))
    gap = radius-2*mass
    gap_proper_rate = sp.simplify(-speed-2*mass_rate*advanced_rate)
    outgoing_ray_rate = sp.simplify(redshift/2)

    # Медленно меняющийся внешний ориентир для глобального горизонта.
    horizon_offset = 8*mass*mass_rate
    event_radius = 2*mass+horizon_offset
    event_ray_rate = sp.simplify(
        (1-2*mass/event_radius)/2
    )
    quasistatic_residual = sp.simplify(2*mass_rate-event_ray_rate)
    return dict(
        radius=radius, mass=mass, mass_rate=mass_rate, speed=speed,
        redshift=redshift, advanced_rate=advanced_rate, gap=gap,
        gap_proper_rate=gap_proper_rate,
        outgoing_ray_rate=outgoing_ray_rate,
        horizon_offset=horizon_offset, event_radius=event_radius,
        event_ray_rate=event_ray_rate,
        quasistatic_residual=quasistatic_residual,
    )


def integrate_accreting_event_horizon(
    initial_mass=1.0, added_mass=0.1, duration=10.0,
    start=-80.0, end=80.0, points=801,
):
    """Найти последний выходящий луч при конечном плавном притоке массы."""
    import numpy as np
    from scipy.integrate import solve_ivp

    def mass(v):
        return initial_mass+added_mass*(1+np.tanh(v/duration))/2

    def ray(v, radius):
        return [(1-2*mass(v)/radius[0])/2]

    advanced_times = np.linspace(end, start, points)
    final_radius = 2*mass(end)
    solution = solve_ivp(
        ray, (end, start), [final_radius], t_eval=advanced_times,
        rtol=1e-11, atol=1e-13,
    )
    times = solution.t[::-1]
    event_radius = solution.y[0][::-1]
    masses = mass(times)
    apparent_radius = 2*masses
    return dict(
        advanced_time=times, mass=masses,
        apparent_radius=apparent_radius,
        event_radius=event_radius,
        offset=event_radius-apparent_radius,
    )




if __name__ == '__main__':
    result = relational_quantities()
    print('L_loc минус реляционная запись:',
          sp.expand(result['compact']-result['expanded']))
