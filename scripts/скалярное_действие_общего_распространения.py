"""Скалярный кандидат: точное статическое соответствие и общий закон волн.

Пробное действие, не установленная динамика гипотезы. Не полное тензорное действие. q=(1-s)/(1+s), физическая ветвь 0<=q<1.
Нормировка связи Ψ выбрана как конкретный исследуемый класс.
"""
import sympy as sp

from слабополевое_сравнение_ото import exact_static_reduction


def action_data():
    exterior = exact_static_reduction()
    q = exterior['q']
    c, kappa, mu = sp.symbols('c kappa mu', positive=True)
    qt, pt, zt = sp.symbols('qt pt zt', real=True)
    p, z = sp.symbols('p z', real=True)
    gq, gp, gz = sp.symbols('gq gp gz', nonnegative=True)
    s = exterior['s']
    n = exterior['refractive_index']
    spatial_scale = (1+q)**2
    Ct = sp.factor(spatial_scale**3/s)
    Cs = sp.factor(s*spatial_scale)
    Cm = sp.factor(s*spatial_scale**3)
    theta = kappa*(n**2*qt**2/c**2-gq)/2
    # Ψ=(p+iz)/sqrt(2); обе вещественные компоненты сохраняются.
    matter = (Ct*(pt**2+zt**2)-c**2*Cs*(gp+gz)-Cm*mu**2*(p**2+z**2))/2
    L = theta+matter
    energy = sp.factor(sum(sp.diff(L,v)*v for v in (qt,pt,zt))-L)
    distance = -q**3/3-2*q**2-7*q-8*sp.log(1-q)
    return dict(q=q,c=c,kappa=kappa,mu=mu,qt=qt,pt=pt,zt=zt,p=p,z=z,
                gq=gq,gp=gp,gz=gz,s=s,n=n,Ct=Ct,Cs=Cs,Cm=Cm,
                theta=theta,matter=matter,L=L,energy=energy,distance=distance)


def static_coefficient_condition():
    """Статическая вакуумная семья q=a/r для всех a фиксирует K' и V'."""
    q,a=sp.symbols('q a',positive=True)
    Kp,Vp=sp.symbols('Kprime Vprime',real=True)
    residual=Kp*q**4/(2*a**2)-Vp
    numerator=sp.expand(residual*a**2)
    conditions=sp.Poly(numerator,a).all_coeffs()
    return sp.solve(conditions,(Kp,Vp),dict=True)


def finite_energy_plateau():
    """Семейство начальных данных с почти нулевым темпом и конечной энергией.

    q=(1-epsilon)f(x), f=1 на носителе Ψ, плавно спадает вне его.
    qdot=Rdot=0; при фиксированном заряде фазовая энергия ~1/Ct.
    Iq — интеграл |grad f|², IQ — интеграл Q(x)²/(4R²).
    Это начальные состояния, а не стационарные решения с источником.
    """
    e=action_data()
    epsilon=sp.symbols('epsilon',positive=True)
    Iq,IQ,IR,IG=sp.symbols('Iq IQ IR IG',positive=True)
    plateau={e['q']:1-epsilon}
    energy=(e['kappa']*(1-epsilon)**2*Iq/2
            +IQ/e['Ct'].subs(plateau)
            +e['c']**2*e['Cs'].subs(plateau)*IG
            +e['mu']**2*e['Cm'].subs(plateau)*IR)
    return dict(epsilon=epsilon,energy=energy,kappa=e['kappa'],Iq=Iq)
