"""Сферическое приведение L_loc и локальные тождества, без заданного сжатия."""
from functools import lru_cache
import sympy as sp


@lru_cache(maxsize=1)
def equations():
    r = sp.Symbol('r', positive=True)
    q = sp.Matrix(sp.symbols('u a b h p z', real=True))
    v = sp.Matrix(sp.symbols('ut at bt ht pt zt', real=True))
    g = sp.Matrix(sp.symbols('ur ar br hr pr zr', real=True))
    acc = sp.Matrix(sp.symbols('utt att btt htt ptt ztt', real=True))
    mixed = sp.Matrix(sp.symbols('utr atr btr htr ptr ztr', real=True))
    second = sp.Matrix(sp.symbols('urr arr brr hrr prr zrr', real=True))
    au, ax, aw, c, scale, lx, lw, mass = sp.symbols(
        'A_u A_X A_w c Lambda4 lambda_X lambda_w m', positive=True)
    coupling = sp.Symbol('g', nonnegative=True)
    u, a, b, h, p, z = q
    s = sp.exp(-u)
    dr, dtan = sp.exp(2*(a+b)), sp.exp(2*a)
    weights = sp.diag(au, 3*ax, ax, aw, 1, 1)
    weights[1, 2] = weights[2, 1] = ax
    kinetic = (v.T*weights*v)[0]
    cross = (v.T*weights*g)[0]
    radial = (g.T*weights*g)[0]
    angular = 4*ax*b*b+2*aw*h*h
    potential = (scale*(2*(sp.cosh(u)-1)-u*u)
                 +lx*(3*a*a+2*a*b+b*b)**2+lw*h**4)
    matter = mass*mass*(p*p+z*z)/2+coupling*(p*p+z*z)**2/4
    lagrangian = (r*r*(kinetic/(2*s)-c*h*cross-s*c*c*dr*radial/2
                      -potential-s*matter)-s*c*c*dtan*angular/2)

    def time(expr):
        return sum(sp.diff(expr, q[i])*v[i]+sp.diff(expr, v[i])*acc[i]
                   +sp.diff(expr, g[i])*mixed[i] for i in range(6))

    def space(expr):
        return sp.diff(expr, r)+sum(
            sp.diff(expr, q[i])*g[i]+sp.diff(expr, v[i])*mixed[i]
            +sp.diff(expr, g[i])*second[i] for i in range(6))

    momentum = sp.Matrix([sp.diff(lagrangian, x) for x in v])
    flux = sp.Matrix([sp.diff(lagrangian, x) for x in g])
    residual = sp.Matrix([time(momentum[i])+space(flux[i])
                          -sp.diff(lagrangian, q[i]) for i in range(6)])
    energy = (v.T*momentum)[0]-lagrangian
    energy_flux = (v.T*flux)[0]
    charge = p*momentum[5]-z*momentum[4]
    charge_flux = p*flux[5]-z*flux[4]
    return dict(r=r, q=q, v=v, g=g, acc=acc, mixed=mixed, second=second,
                s=s, weights=weights, lagrangian=lagrangian,
                residual=residual, momentum=momentum, flux=flux,
                energy=energy, energy_flux=energy_flux,
                charge=charge, charge_flux=charge_flux, time=time, space=space)


@lru_cache(maxsize=1)
def homogeneous_source():
    """Однородный сектор того же L_loc; заряд исключается после вариации фазы."""
    e = equations()
    u = e['q'][0]
    radius, amplitude_speed, omega, density = sp.symbols(
        'R R_t Omega n', positive=True)
    replacements = dict(zip(e['q'][1:], [0, 0, 0, radius, 0]))
    replacements.update(zip(e['v'][1:], [0, 0, 0, amplitude_speed, radius*omega]))
    replacements.update(dict.fromkeys(e['g'], 0))
    lagrangian = sp.simplify((e['lagrangian']/e['r']**2).subs(replacements))
    charge = sp.diff(lagrangian, omega)
    rotation = sp.solve(charge-density, omega)[0]
    # При фиксированном заряде используется L-n*Omega, а не подстановка в L.
    reduced = sp.simplify((lagrangian-density*omega).subs(omega, rotation))
    static_energy = -reduced.subs({e['v'][0]: 0, amplitude_speed: 0})
    potential = -lagrangian.subs({e['v'][0]: 0, amplitude_speed: 0,
                                  omega: 0, radius: 0})
    bare_matter_energy = sp.simplify((static_energy-potential)/e['s'])
    return dict(u=u, s=e['s'], R=radius, R_t=amplitude_speed, Omega=omega,
                n=density, lagrangian=lagrangian, charge=charge,
                rotation=rotation, reduced=reduced, energy=static_energy,
                potential=potential, matter=bare_matter_energy)


if __name__ == '__main__':
    result = equations()
    print('Сферическая постановка: u, a, b, h, p, z; шесть связанных уравнений.')
    print('Плотность заряда:', result['charge'])
    print('Поток заряда:', result['charge_flux'])
    print('Численная эволюция не выполнена.')
