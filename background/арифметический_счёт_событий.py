"""Точные проверки конечного счёта общих меток и фазовых отсчётов."""

import sympy as sp


def orthogonal_cycle(states):
    """Фазовый цикл с D уровнями энергии в единицах h/период.

    Перекрытия состояний считаются точно в поле корня степени D
    из единицы, без вычисления комплексных экспонент с округлением.
    """
    if states < 2:
        raise ValueError("Для проверки нужны хотя бы два состояния.")
    root = sp.Symbol("z")
    modulus = sp.Poly(sp.cyclotomic_poly(states, root), root)
    for separation in range(1, states):
        terms = sum(root**((level*separation) % states) for level in range(states))
        if not sp.Poly(terms, root).rem(modulus).is_zero:
            raise ArithmeticError("Фазовые состояния не ортогональны.")
    return sp.Rational(sum(range(states)), states)


def dyadic_comparison(exponent):
    """Локальные сигнальные отсчёты при взаимно обратных доплеровских множителях."""
    scale = sp.Integer(2)**exponent
    speed = (scale**2-1)/(scale**2+1)
    gamma = (scale+1/scale)/2
    # Единицы c=1. Энергия и импульс пробного тела выражены через mc².
    energy, momentum = gamma, gamma*speed
    phase_rate = energy-momentum*speed
    return dict(scale=scale, speed=speed, gamma=gamma, phase_rate=phase_rate,
                phase_action=sp.simplify(phase_rate*gamma),
                energy_identity=sp.simplify(energy**2-momentum**2))


def conserved_phase_count():
    """Однородная ячейка Ψ с фиксированным зарядом и без радиального импульса."""
    rate, charge, mass_scale, amplitude_squared, frequency = sp.symbols(
        "s Q mu R2 Omega", positive=True)
    local_energy = charge**2/(2*amplitude_squared)+mass_scale**2*amplitude_squared/2
    reference_energy = rate*local_energy
    phase_speed = sp.diff(reference_energy, charge)
    stationary_amplitude = sp.solve(sp.diff(local_energy, amplitude_squared),
                                    amplitude_squared)[0]
    fixed_count_amplitude = sp.solve(phase_speed-frequency, amplitude_squared)[0]
    return dict(
        variables=(rate, charge, mass_scale, amplitude_squared, frequency),
        stationary_speed=phase_speed.subs(amplitude_squared, stationary_amplitude),
        fixed_count_amplitude=fixed_count_amplitude,
        fixed_count_local_energy=sp.simplify(local_energy.subs(amplitude_squared, fixed_count_amplitude)),
        fixed_count_reference_energy=sp.simplify(
            reference_energy.subs(amplitude_squared, fixed_count_amplitude)),
    )


def coherent_halving():
    """Перекрытие двух когерентных состояний ячейки с тем же средним зарядом."""
    rate, charge, mass_scale, frequency, hbar = sp.symbols(
        "s Q mu Omega hbar", positive=True)
    position = sp.sqrt(charge*rate/frequency)
    momentum = sp.sqrt(charge*frequency/rate)
    position_change = position-position.subs(rate, rate/2)
    momentum_change = momentum.subs(rate, rate/2)-momentum
    exponent = sp.simplify((mass_scale*position_change**2
                            + momentum_change**2/mass_scale)/(2*hbar))
    minimum_exponent = charge*(3/sp.sqrt(2)-2)/hbar
    return dict(variables=(rate, charge, mass_scale, frequency, hbar),
                exponent=exponent, minimum_exponent=minimum_exponent)


def halving_wait():
    """Нижняя граница суммы опорных интервалов при фиксированной различимости."""
    rate, energy, distance, hbar = sp.symbols("s0 E delta hbar", positive=True)
    count = sp.symbols("n", integer=True, positive=True)
    bound = hbar*distance/(energy*sp.sqrt(rate))
    cumulative = bound*(2**(count/2)-1)/(sp.sqrt(2)-1)
    return count, bound, cumulative


def main():
    for states in (2, 3, 4, 8, 16, 32, 64):
        energy = orthogonal_cycle(states)
        assert energy == sp.Rational(states-1, 2)
        price = sp.simplify(sp.Rational(3, 2)*sp.log(states, 2))
        assert sp.simplify((2**(price*sp.Rational(2, 3))-1)/2-energy) == 0
        print("Число общих меток:", states, "Цена для единичного треугольника:", price,
              "Энергия в единицах h/период:", energy)
    for exponent in (0, 1, 2, 4, 8, 16):
        result = dyadic_comparison(exponent)
        assert result["phase_action"] == 1 and result["energy_identity"] == 1
        print("Доплеровский множитель:", result["scale"], "Фактор Лоренца:",
              result["gamma"], "Собственный ход:", result["phase_rate"])
    phase = conserved_phase_count()
    rate, charge, mass_scale, _, frequency = phase["variables"]
    assert sp.simplify(phase["stationary_speed"]-rate*mass_scale) == 0
    assert sp.simplify(phase["fixed_count_amplitude"]-rate*charge/frequency) == 0
    assert sp.limit(phase["fixed_count_local_energy"], rate, 0, dir="+") == sp.oo
    assert sp.limit(phase["fixed_count_reference_energy"], rate, 0, dir="+") == charge*frequency/2
    print("При фиксированном фазовом ходе:", phase["fixed_count_amplitude"],
          phase["fixed_count_local_energy"], phase["fixed_count_reference_energy"])
    overlap = coherent_halving()
    rate, charge, mu, omega, hbar = overlap["variables"]
    exponent = overlap["exponent"]
    assert sp.simplify(exponent.subs(rate, sp.sqrt(2)*omega/mu)
                       - overlap["minimum_exponent"]) == 0
    print("Перекрытие при уменьшении хода вдвое — показатель:", exponent)
    print("Минимальный показатель при фиксированном заряде:", overlap["minimum_exponent"])
    print("Фиксированный заряд:", float(exponent.subs({rate: 1e-10, charge: 2, mu: 1,
                                                        omega: .5, hbar: 1})))
    print("Заряд сильно замедлившегося ядра:", float(sp.exp(-exponent.subs(
        {rate: 1e-10, charge: 4.454779353117491e-13, mu: 1, omega: .5, hbar: 1}))))
    count, bound, cumulative = halving_wait()
    assert sp.simplify(cumulative.subs(count, count+1)-cumulative-bound*2**(count/2)) == 0
    print("Нижняя граница суммарного ожидания:", cumulative)


def charged_clock(side_weight):
    """Три уровня одного заряда с одинаковыми весами крайних уровней."""
    x = sp.Symbol("x", real=True)
    v, cost, energy, mu, charge, hbar = sp.symbols("v B K mu Q hbar", positive=True)
    weights = (side_weight, 1-2*side_weight, side_weight)
    levels = [mu*charge+2*hbar*mu*j for j in range(3)]
    mean = sum(p*k for p, k in zip(weights, levels))
    overlap = sum(p*sp.exp(-sp.I*(j-1)*x) for j, p in enumerate(weights))
    functional = v**2*energy+cost*(1-v)**2
    root, = sp.solve(sp.diff(functional, v), v)
    total = sp.factor(functional.subs(v, root))
    period = sp.pi/(mu*root**2)
    limit = period*(total*root-root**2*mu*charge)/(sp.pi*hbar)
    return dict(x=x, energy=energy, root=root, total=total, mean=sp.expand(mean),
                overlap=sp.simplify(sp.expand_complex(overlap)),
                limit=sp.simplify(limit.subs(energy, mean)))


def inverse_response():
    """Стационарная энергия одной ячейки при кубической поправке."""
    u, k, b, alpha = sp.symbols("u K B alpha", positive=True)
    interaction = b*u**2*(1-alpha*u)
    total = k*(1-u)**2+interaction
    source = sp.solve(sp.diff(total, u), k)[0]
    return u, k, b, alpha, total, source


def coupled_response(matrix, sources):
    """Корни хода и полная энергия после решения связи нескольких ячеек."""
    diagonal = sp.diag(*sources)
    ones = sp.ones(len(sources), 1)
    roots = ((matrix+diagonal).inv()*matrix*ones).applyfunc(sp.cancel)
    deficit = ones-roots
    total = roots.dot(diagonal*roots)+deficit.dot(matrix*deficit)
    return roots, sp.cancel(total)


def phase_action():
    """Переменная действия свободной гармоники и её энергия."""
    amplitude, frequency = sp.symbols("A omega", positive=True)
    angle = sp.Symbol("phi", real=True)
    position = amplitude*sp.sin(angle)
    momentum = amplitude*frequency*sp.cos(angle)
    action = sp.integrate(momentum*position.diff(angle), (angle, 0, 2*sp.pi))/(2*sp.pi)
    energy = (momentum**2+frequency**2*position**2)/2
    return amplitude, frequency, action, sp.trigsimp(energy)


def phase_sources():
    """Вариации частоты одной моды при фиксированном опорном k."""
    c, mu, action = sp.symbols("c mu J", positive=True)
    k = sp.Matrix(sp.symbols("k0:3", real=True))
    u = sp.Symbol("u")
    chi = sp.Matrix(sp.symbols("chi0:3"))
    # Варьируем все элементы, симметричные производные затем совпадают.
    sigma = sp.Matrix(3, 3, sp.symbols("sigma0:9"))
    base = sp.sqrt(mu**2+c**2*k.dot(k))
    frequency = (1-u)*base-c**2*k.dot(sigma*k)/base-2*c*chi.dot(k)
    source = -action*frequency
    return (c, mu, action, k, base, source.diff(u),
            chi.applyfunc(source.diff), sigma.applyfunc(source.diff))


def stationary_phase_response():
    """Проверка зависимости ответа от собственной энергии Θ."""
    scale, action, frequency, rate = sp.symbols("B J omega s", positive=True)
    energy = scale*(1-rate)**2/2+action*frequency*rate
    solution, = sp.solve(energy.diff(rate), rate)
    return scale, action, frequency, solution


def phase_motion():
    """Энергия и начальное ускорение из фазового действия."""
    s, r, mass, c, gradient = sp.symbols("s r M c ds", positive=True)
    velocity = sp.Symbol("V", real=True)
    lagrangian = -mass*s*sp.sqrt(1-velocity**2/(c*r)**2)
    momentum = lagrangian.diff(velocity)
    energy = sp.simplify(momentum*velocity-lagrangian)
    inertia = momentum.diff(velocity).subs(velocity, 0)
    released = lagrangian.diff(s).subs(velocity, 0)*gradient/inertia
    return (s, r, mass, c, gradient, velocity), energy, sp.simplify(released)


def fall_or_engine(law, engine=False, tolerance=1e-11):
    """Сравнить отпуск и разгон до встречи, не задавая скорость встречи."""
    from scipy.integrate import solve_ivp

    x, p = sp.symbols("x p", real=True)
    rate = sp.Rational(4, 5) if engine else (4+x)/5
    light = law(rate)
    force = -sp.Rational(1, 5) if engine else 0
    energy = sp.sqrt(rate**2+light**2*p**2)
    motion = sp.lambdify((x, p), (energy.diff(p), force-energy.diff(x)), "math")
    read = sp.lambdify((x, p), (energy, energy/rate-1, energy.diff(p)/light), "math")

    def encounter(_, state):
        return state[0]

    encounter.terminal = True
    result = solve_ivp(lambda _, state: motion(*state), (0, 20), (1, 0),
                       method="DOP853", events=encounter, rtol=tolerance,
                       atol=tolerance/100, max_step=0.2)
    if not result.t_events[0].size:
        raise ArithmeticError("Встреча с приёмником не найдена.")
    initial = read(1, 0)[0]
    error = max(abs(read(a, b)[0]-initial-float(force)*(a-1)) for a, b in result.y.T)
    _, kinetic, beta = read(*result.y_events[0][0])
    return result.t_events[0][0], kinetic, beta, error


if __name__ == "__main__":
    main()
