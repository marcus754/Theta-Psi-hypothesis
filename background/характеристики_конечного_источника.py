"""Характеристики совместного сферического оператора выбранной ветви.

Коэффициенты относятся к F=1+ξz²/2, ca=2εF, cs=4F,
ct=−8F/3−2εF/(1−2ε), dr=−4Fz. Переменные g — запись Θ,n.
Пробные часы в замороженном состоянии явно отделены от полной системы.
"""

import numpy as np
import sympy as s
from scipy.integrate import simpson
from functools import lru_cache
from .конечный_источник_тетта import equations, vacuum_charge, operator, center


@lru_cache(None)
def constrained_symbol():
    """Главная часть после вариации N,β; калибровка δx=δη=0.

    y — поперечная сферическая деформация, z — амплитудная мода.
    Угловые фоновые градиенты имеют меньший порядок и в символ не входят.
    Фазовая мода отдельно даёт u=1. Знаки производных: ∂t→−v, ∂r→1.
    """
    f,h,e,v,y,z,b,a=s.symbols('F Fz eps v y z beta aN')
    c=-2*f*e/(1-2*e)
    lag=f*(-4*b*v*y-2*v*v*y*y)-2*h*(v*b*z+2*v*v*y*z)
    lag+=c*(b+2*v*y)**2/2+e*f*a*a
    lag+=2*f*y*y+4*f*a*y+4*h*y*z+2*h*a*z+(v*v-1)*z*z/2
    constraints=s.solve([s.diff(lag,b),s.diff(lag,a)],(b,a))
    matrix=s.hessian(lag.subs(constraints),(y,z)).applyfunc(s.factor)
    delta=s.symbols('delta')  # delta=dr+4Fz; фиксированная ветвь имеет delta=0.
    general=lag+delta*(v*b*z+2*v*v*y*z)
    general_constraints=s.solve([s.diff(general,b),s.diff(general,a)],(b,a))
    general_matrix=s.hessian(general.subs(general_constraints),(y,z))
    kinetic=matrix.diff(v,2)/2
    gradient=-matrix.subs(v,0)
    return dict(variables=(f,h,e,v),lag=lag,constraints=constraints,
                matrix=matrix,kinetic=kinetic,gradient=gradient,
                general_matrix=general_matrix,delta=delta)


def radial_speeds(z,xi,eps):
    """Квадраты скоростей двух связанных мод относительно U,e.

    Для устойчивости вычисления решается уравнение для d=u−1,
    а не вычитаются почти равные корни квадратного многочлена по u.
    """
    f=1+xi*np.asarray(z)**2/2; h=xi*np.asarray(z)
    aa=f*(eps-2)+(12*eps-6)*h*h
    bb=12*eps*h*h; cc=4*eps*h*h
    disc=bb*bb-4*aa*cc
    root=np.sqrt(disc)
    u1=1+(-bb+root)/(2*aa); u2=1+(-bb-root)/(2*aa)
    return np.minimum(u1,u2),np.maximum(u1,u2)


@lru_cache(None)
def common_cone_matching():
    """Следующая ветвь: один конус после всех сферических смешений.

    At и dr определяются равенством приведённых K и G. Эти коэффициенты
    не входят в стационарные уравнения при z0=θ=0, поэтому ранее найденные
    профили сохраняются. Энергетическая граница этим ещё не установлена.
    """
    x=constrained_symbol(); F,h,e,v=x['variables']
    dr,At=s.symbols('dr At')
    matrix=x['general_matrix'].subs(x['delta'],dr+4*h)
    matrix[1,1]+=(At-1)*v*v
    K=matrix.diff(v,2)/2; G=-matrix.subs(v,0)
    solution=s.solve([K[0,1]-G[0,1],K[1,1]-G[1,1]],(dr,At),dict=True)[0]
    matched=matrix.subs(solution).applyfunc(s.factor)
    return dict(variables=(F,h,e,v),parameters=(dr,At),solution=solution,
                matrix=matched,kinetic=matched.diff(v,2)/2,
                gradient=-matched.subs(v,0))


def local_clock_trial(r,y,dy,omega,xi,eps):
    """Покойный масштаб только при пренебрежении откликом Θ на часы.

    Это диагностический замороженный оператор Ψ, а не автоматически
    частота связанной нормальной моды внутри ненулевого Ψ.
    """
    nu,a,l,z,p=y
    ap,lp=dy[1],dy[2]
    inv=np.exp(-2*l)
    r3=2*(-np.expm1(-2*l)+2*r*lp*inv)/r**2
    rg=r3-2*inv*(ap+a*a+(2/r-lp)*a)
    geom=rg+eps*inv*a*a
    return 1-xi*geom


def diagnostics(result,xi,eps,observer=20.):
    outer=result.x[-1]; w=result.p[0]
    mass,nuinf=vacuum_charge(outer,result.y[0,-1],result.y[1,-1],eps)
    r=np.linspace(result.x[0],observer,6000)
    y=result.sol(r); dy=equations(r,y,w,xi,eps)
    umin,umax=radial_speeds(y[3],xi,eps)
    lapse=np.exp(y[0]-nuinf)
    base=np.exp(y[2])/lapse
    A,B,P=center(y[0,0],y[3,0],w,xi,eps)
    nc=y[0,0]-A*r[0]**2/2
    core_time=np.exp(nuinf-nc)*(r[0]+(B-A/2)*r[0]**3/3)
    core_u=radial_speeds(y[3,0]-P*r[0]**2/2,xi,eps)
    time_phase=core_time+simpson(base,x=r)
    time_slow=core_time/np.sqrt(core_u[0])+simpson(base/np.sqrt(umin),x=r)
    time_fast=core_time/np.sqrt(core_u[1])+simpson(base/np.sqrt(umax),x=r)
    m2=local_clock_trial(r,y,dy,w,xi,eps)
    trial=lapse*np.sqrt(m2) if np.all(m2>=0) else None
    # Полные уравнения проверяются производной независимого интерполянта.
    actual=result.sol(result.x,1)
    expected=equations(result.x,result.y,w,xi,eps)
    defect=np.max(np.abs(actual-expected)/(1+np.abs(expected)))
    rr=result.x; yy=result.y
    nu,a,l,z,p=yy; ap,lp,pp=actual[1],actual[2],actual[4]
    inv=np.exp(-2*l); f=1+xi*z*z/2; fz=xi*z; ca=2*eps*f
    r3=2*(-np.expm1(-2*l)+2*rr*lp*inv)/rr**2
    h0=ca*a*a*inv/2+z*z*w*w*np.exp(-2*nu)/2-f*r3+p*p*inv/2+z*z/2
    d=ca*a+2*fz*p
    dp=2*eps*fz*p*a+ca*ap+2*xi*p*p+2*fz*pp
    h=h0+inv*((2/rr-lp)*d+dp)
    angular=operator()[3](rr,*yy,w,xi,eps,ap,lp,pp)
    # Фаза уже имеющегося стационарного источника общая: ωt.
    # Она сама по себе не является набором одинаковых местных эталонов.
    return dict(observer=float(observer),time_phase=float(time_phase),
                time_slow=float(time_slow),time_fast=float(time_fast),
                min_u=float(np.min(umin)),max_u=float(np.max(umax)),
                min_mass_trial_squared=float(np.min(m2)),
                min_clock_trial=float(np.min(trial)) if trial is not None else None,
                min_coordinate_phase_speed=float(np.min(1/base)),
                interpolation_defect=float(defect),
                hamiltonian_defect=float(np.max(np.abs(h))),
                radial_constraint_defect=0.,
                angular_equation_defect=float(np.max(np.abs(angular))),
                mass=float(mass),clock_status=('условный замороженный процесс'
                    if trial is not None else 'нет вещественной пробной покойной частоты'))
