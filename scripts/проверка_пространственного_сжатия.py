"""Энергия явной последовательности при фиксированном общем заряде."""
import math
from scipy.integrate import quad


def f(y):
    return (1-y*y)**2 if y < 1 else 0.0


def df(y):
    return -4*y*(1-y*y) if y < 1 else 0.0


def h(y):
    if y <= 1:
        return 1.0
    if y >= 2:
        return 0.0
    z = y-1
    return 1-3*z*z+2*z**3


def dh(y):
    if y <= 1 or y >= 2:
        return 0.0
    z = y-1
    return -6*z+6*z*z


def ddh(y):
    if y <= 1 or y >= 2:
        return 0.0
    z = y-1
    return -6+12*z


def integrate(fun, lo, hi):
    return 4*math.pi*quad(lambda y: y*y*fun(y), lo, hi,
                         epsabs=1e-11, epsrel=1e-10)[0]


def main():
    # C¹-профили имеют конечную энергию. Их сглаживание сохраняет оценки.
    cf = integrate(lambda y: f(y)**2, 0, 1)
    cg = integrate(lambda y: df(y)**2, 0, 1)
    ch = integrate(lambda y: h(y)**2, 0, 1)+integrate(lambda y: h(y)**2, 1, 2)
    cd = integrate(lambda y: dh(y)**2, 1, 2)
    clap = integrate(lambda y: (ddh(y)+2*dh(y)/y)**2, 1, 2)
    charge, mass, field_mass, kappa = 1.0, 1.0, 1.0, 1.0
    print('λ; s в центре; старая энергия; новый барьер вторых производных')
    totals = []
    barriers = []
    for scale in (0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001):
        logscale = math.log(scale)
        weighted = integrate(lambda y: (1+kappa*math.exp(4*logscale*h(y)))
                             *math.exp(4*logscale*h(y))*dh(y)**2, 1, 2)
        etheta_grad = 6*scale*logscale**2*weighted
        assert etheta_grad <= 6*(1+kappa)*scale*logscale**2*cd*(1+1e-10)
        etheta_pot = 6*field_mass**2*scale**3*logscale**2*ch
        eq = charge**2*scale/(2*cf)
        eg = cg*scale/2
        em = mass**2*cf*scale**3/2
        total = eq+eg+em+etheta_grad+etheta_pot
        # u=-ln(s)=-2*ln(lambda)*h(x/lambda).
        # (1/2) integral (Delta u)^2 = 2*ln(lambda)^2*clap/lambda.
        barrier = 2*logscale**2*clap/scale
        # Проверяем заряд независимо от вычисленной энергии.
        omega = charge*scale/cf
        reconstructed = omega*integrate(lambda y: (f(y)/scale)**2/scale**2, 0, 1)*scale**3
        assert math.isclose(reconstructed, charge, rel_tol=1e-10)
        totals.append(total)
        barriers.append(barrier)
        print(f'{scale:.0e}; {scale**2:.0e}; {total:.7g}; {barrier:.7g}')
    assert all(a > b for a, b in zip(totals, totals[1:]))
    assert all(a < b for a, b in zip(barriers, barriers[1:]))
    print('Заряд сохранён; оценка энергии Θ выполнена; энергия уменьшается при сжатии.')
    print('Квадрат лапласиана нового действия расходится на той же последовательности.')


def проверить_время():
    cr = integrate(lambda y: (f(y)+y*df(y))**2, 0, 1)
    assert cr > 0
    # Проверяем кинетическую массу конечной разностью профилей при фиксированном x.
    for scale in (0.1, 0.01, 0.001):
        step = scale*1e-5

        def profile_derivative(y):
            radius = scale*y
            return (f(radius/(scale+step))/(scale+step)
                    -f(radius/(scale-step))/(scale-step))/(2*step)

        numeric_mass = scale*integrate(lambda y: profile_derivative(y)**2, 0, 1)
        assert math.isclose(numeric_mass, cr/scale**3, rel_tol=1e-7)

    max_energy, initial = 20.0, 0.1
    prefactor = math.sqrt(cr/(2*max_energy))
    print('C_R =', cr, '; E_max =', max_energy)
    print('λ; нижняя граница времени удалённого Θ–Ψ-наблюдателя от λ₀=0.1')
    for target in (0.01, 0.0001, 0.000001, 0.00000001):
        analytic = 2*prefactor*(target**-0.5-initial**-0.5)
        # Интегрируем в переменной u=ln λ для больших диапазонов масштабов.
        numeric = quad(lambda u: prefactor*math.exp(-u/2),
                       math.log(target), math.log(initial))[0]
        assert math.isclose(numeric, analytic, rel_tol=1e-10)
        print(f'{target:.0e}; {analytic:.9g}')
    print('Кинетическая масса профиля и нижняя граница времени: проверены.')


if __name__ == '__main__':
    main()
    проверить_время()
