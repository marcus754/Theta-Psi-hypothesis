"""Нелинейные проверки полного A₂: I016–I021, не произвольный PDE-решатель.

Точные условия продолжимости и автоматическое построение конечного
одно-конечного источника с решением обеих связей для e=0. Вакуумные лучи
и динамический эталон используют уже имеющийся сферический оператор.
"""
import math

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
import sympy as s

R = s.Symbol("R", positive=True)


def zero(x):
    return s.cancel(x) == 0


def order_at_zero(expr):
    """Порядок аналитической функции от rho=R², либо None для тождественного нуля."""
    x = s.cancel(expr)
    if x == 0:
        return None
    n, d = s.fraction(x)
    p, q = s.Poly(n, R), s.Poly(d, R)
    m = min(k[0] for k, _ in p.terms())-min(k[0] for k, _ in q.terms())
    if m < 0 or m % 2:
        raise ValueError("Неаналитическая функция по rho в вакууме.")
    return m//2


def constraints_at_node(p):
    """I017: W — слабый предел, C — компактные узловые данные.
    Применимость: двойная ветвь I014, U(1)-гладкий аналитический вакуум,
    низшие фазовые связи нулевые, положительная вакуумная кинетика.
    """
    alpha, beta = s.cancel(p["er"]/R), s.cancel(p["ek"]/R**2)
    a, b = order_at_zero(alpha), order_at_zero(beta)
    out = dict(alpha_order=a, beta_order=b, scope="I017: одна и та же вакуумная ориентация, данные I015")
    if a is None and b is None:
        out.update(W="PASS_NECESSARY", C="NO_DIRECTION_OBSTRUCTION",
                   explanation="j=0; это не доказательство всех нелинейных связей.")
    elif a is None or (b is not None and a >= b):
        out.update(W="FAIL", C="NOT_INFERRED",
                   explanation="Слабый пакет вынуждает ненулевой или расходящийся U; I017, (2).")
    else:
        out.update(W="PASS_NECESSARY", C="FAIL",
                   acceleration_pole_residue=4,
                   explanation="Компактный узловой источник: A=-P'/P, P=(1-r²)^4; (1-r)A→4.")
    return out


def vacuum_parameters(p):
    F0 = s.limit(p["F"], R, 0, dir="+")
    P0 = s.limit(-p["As"], R, 0, dir="+")
    if F0.is_positive is not True or P0.is_positive is not True:
        raise ValueError("Не установлена положительная вакуумная нормировка.")
    if not zero(s.limit(p["U"], R, 0, dir="+")):
        raise ValueError("Контроль требует асимптотически плоский вакуум U(0)=0.")
    return float(F0), float(P0)


def material_functions(p):
    """Полный e=0 сектор I021 после обратимой смены переменных."""
    F0, _ = vacuum_parameters(p)
    f0 = s.limit(p["F"], R, 0, dir="+")
    F = p["F"]
    H = s.cancel(-f0*p["As"]/F+3*f0*s.diff(F,R)**2/F**2)
    V = s.cancel((f0/F)**2*p["U"])
    # На вещественной оси функции гладкие и чётные.
    Hn = s.lambdify(R, H, "numpy")
    Vn = s.lambdify(R, V, "numpy")
    return F0, Hn, Vn, float(s.limit(H, R, 0, dir="+")), float(s.limit(s.diff(V,R,2), R, 0, dir="+"))


def core_data(compactness, F0, H0):
    """r_core=1, X=0, mX=P0(1-r²)^4. μ(r)=2GM(r).
    Разрешены произвольные положительные конечные компактности a.
    """
    r = s.Symbol("r", real=True)
    I = s.integrate(r**2*(1-r**2)**8, (r,0,1))
    G = 1/(16*math.pi*F0)
    P0 = math.sqrt(compactness/(4*math.pi*G*H0*float(I)))
    mass_poly = s.integrate(r**2*(1-r**2)**8, r)
    normalized = s.lambdify(r, mass_poly/I, "numpy")
    rr = np.linspace(0.001, 1., 129)
    mu = compactness*normalized(rr)
    v = np.sqrt(mu/rr)
    # Обе связи при J=0 проверяются через точную производную μ.
    mu_prime = compactness*rr**2*(1-rr**2)**8/float(I)
    vp = (mu_prime/rr-mu/rr**2)/(2*v)
    rho = H0*P0**2*(1-rr**2)**8/2
    hamilton = 4*vp*v/rr+2*v**2/rr**2
    residual = np.max(np.abs(hamilton-16*math.pi*G*rho))/(1+np.max(16*math.pi*G*rho))
    probe = (1+compactness)/2 if compactness > 1 else 1.2
    vv = math.sqrt(compactness/probe)
    return dict(compactness=compactness, M=compactness/(2*G),
                P0=P0, hamiltonian_relative_residual=float(residual),
                smooth_center=True, probe_radius=probe,
                theta_out=2*(1-vv)/probe, theta_in=-2*(1+vv)/probe,
                initial_trapped=bool(vv>1),
                scope="точные одно-конечные начальные связи; не глобальная эволюция")


def bump(r, lo, hi, waves):
    """C³ компактная огибающая с независимым числом осцилляций."""
    x=(r-lo)/(hi-lo)
    if not 0 < x < 1:
        return 0.,0.
    b=(4*x*(1-x))**4
    db=16*(4*x*(1-x))**3*(1-2*x)/(hi-lo)
    f=b*math.sin(waves*math.pi*x)
    fp=db*math.sin(waves*math.pi*x)+b*math.cos(waves*math.pi*x)*waves*math.pi/(hi-lo)
    return f,fp


def choose_frequency(lo, hi, mu0, H0, V2, G, sign):
    """Автоматически ищет строго знаковый квадратичный коэффициент I021."""
    for n in (1,2,4,8,16,32,64):
        def terms(r):
            f,fp=bump(r,lo,hi,n)
            return 8*math.pi*G*r*r*(H0*(1-math.sqrt(mu0/r))*fp*fp+V2*f*f/2)
        value,err=quad(terms,lo,hi,epsabs=1e-9,epsrel=1e-9,limit=max(100,8*n))
        if sign*value > max(20*err,1e-10):
            return n,float(value)
    return None,None


def solve_packet(lo, hi, mu0, p, sign):
    """Решает нелинейную массовую ODE (I021) для исходящего Ψ-пакета.
    Требует положительной местной плотности на проверочной сетке и
    устойчивости знака при уточнении решения. Аналитическая квадратичная
    лемма и конечный численный свидетель различены.
    """
    F0,H,V,H0,V2=material_functions(p)
    G=1/(16*math.pi*F0)
    n,quadratic=choose_frequency(lo,hi,mu0,H0,V2,G,sign)
    if n is None:
        return dict(status="UNRESOLVED",reason="Не найден частотный свидетель в заданном диапазоне.")
    for eps in (0.02,0.01,0.005,0.002,0.001,0.0005):
        def matter(r):
            f,fp=bump(r,lo,hi,n)
            x=eps*f
            J=float(H(abs(x)))*(eps*fp)**2
            rho=J+float(V(abs(x)))
            return rho,J

        def rhs(r,y):
            mu=float(y[0])
            if mu <= 0 or not math.isfinite(mu):
                raise ValueError("Нефизическая масса пробного решения.")
            rho,J=matter(r)
            return [8*math.pi*G*r*r*(rho-math.sqrt(mu/r)*J)]

        try:
            sol=solve_ivp(rhs,(lo,hi),[mu0],method="DOP853",rtol=1e-10,atol=1e-12,
                          max_step=(hi-lo)/(32*n),dense_output=True)
            fine=solve_ivp(rhs,(lo,hi),[mu0],method="DOP853",rtol=1e-12,atol=1e-14,
                           max_step=(hi-lo)/(64*n),dense_output=True)
        except (ValueError, OverflowError, FloatingPointError):
            continue
        if not (sol.success and fine.success):
            continue
        d=float(fine.y[0,-1]-mu0)
        error=abs(fine.y[0,-1]-sol.y[0,-1])
        grid=np.linspace(lo,hi,max(129,32*n+1))
        ms=fine.sol(grid)[0]
        densities=[matter(r)[0] for r in grid]
        gap=np.min(ms/grid-1) if sign < 0 else np.min(1-ms/grid)
        if min(densities)<-1e-10 or gap<=0 or sign*d<=max(50*error,1e-11):
            continue
        # Независимый интегральный контроль изменения массы с найденным μ(r).
        integ,_=quad(lambda r:rhs(r,fine.sol(r))[0],lo,hi,epsabs=1e-11,epsrel=1e-10,
                     limit=max(100,8*n))
        # Измеряем фактическую производную v на внутренних узлах плотного вывода.
        h=(hi-lo)/(1000*n)
        residual=[]
        for r in np.linspace(lo+3*h,hi-3*h,65):
            def vv(t):
                return math.sqrt(float(fine.sol(t)[0])/t)
            v=vv(r)
            vp=(vv(r-2*h)-8*vv(r-h)+8*vv(r+h)-vv(r+2*h))/(12*h)
            rho,J=matter(r)
            kk=vp+4*math.pi*G*r*J
            residual.append(abs(4*kk*v/r+2*v*v/r**2-16*math.pi*G*rho)/(1+16*math.pi*G*abs(rho)))
        return dict(status="WITNESS", radius=[lo,hi], waves=n, amplitude=eps,
                    delta_M=d/(2*G), quadratic_delta_M=quadratic*eps**2/(2*G),
                    local_density_min=float(min(densities)), gap=float(gap),
                    refinement_difference=float(error/(2*G)),
                    mass_integral_residual=float(abs(integ-d)),
                    hamiltonian_relative_residual=float(max(residual)),
                    scope="точные нелинейные начальные связи + численный контроль; не глобальная эволюция")
    return dict(status="UNRESOLVED",reason="Конечный свидетель не прошёл контроль точности и знака.")


def ray_vacuum(mu=2.0):
    """Точный наружный вакуумный контроль PG, не продолжение через источник."""
    def speed(_,y):
        return [1-math.sqrt(mu/y[0])]
    def primitive(r):
        return r+2*math.sqrt(mu*r)+2*mu*math.log(math.sqrt(r)-math.sqrt(mu))
    def event(target):
        def crossing(t,y):
            return y[0]-target
        crossing.terminal=True
        return crossing
    rows=[]
    for r0 in (mu*(1+1e-2),mu*(1+1e-4),0.8*mu):
        exterior=r0>mu
        target=2*mu if exterior else 0.6*mu
        sol=solve_ivp(speed,(0,100*mu),[r0],events=event(target),rtol=1e-11,atol=1e-13,
                      method="DOP853",max_step=mu/10)
        reached=bool(len(sol.t_events[0]))
        rows.append(dict(r0=r0,target=target,reached=reached,time=float(sol.t[-1]),
                         direction="outward" if exterior else "inward",
                         delay_residual=abs(float(sol.t[-1])-(primitive(target)-primitive(r0))) if exterior and reached else None))
    return dict(rows=rows,scope="внутренний луч идёт к внутренней границе вакуумного участка; дальнейшая судьба не установлена")




def vacuum_variation(p):
    """Точный нелинейный радиальный Euler-контроль на двух вакуумных
    профилях. Для F=F0, cs=4F0, U(0)=0 и без вихря после границы:
    I=2FN(L+1/L)+4FrN'/L+
      (ca*r²*E'²+d*(r²B)'²/r²)/(2NL),
    E²=N²+B², B=N sinh(eta), d=ct+8F/3.
    Не назначаем N*L до вариации по L.
    """
    F0=s.limit(p["F"],R,0,dir="+")
    ca=s.limit(p["ca"],R,0,dir="+")
    ct=s.limit(p["ct"],R,0,dir="+")
    cs=s.limit(p["cs"],R,0,dir="+")
    U=s.limit(p["U"],R,0,dir="+")
    if F0.is_positive is not True or not zero(cs-4*F0) or not zero(U):
        return dict(status="UNRESOLVED",reason="Не выполнены предпосылки плоского сферического вакуума.")
    r=s.Symbol("r",positive=True)
    N,L,B,Np,Bp,FF,aa,dd=s.symbols("N L B Np Bp F ca d",real=True)
    Eprime2=(N*Np+B*Bp)**2/(N*N+B*B)
    theta_num=(2*r*B+r*r*Bp)**2/r**2
    density=2*FF*N*(L+1/L)+4*FF*r*Np/L+(aa*r*r*Eprime2+dd*theta_num)/(2*N*L)
    lhs=s.diff(density,L)
    # Внешняя часть Шварцшильда, rg=1. Проверяем вариацию L
    # на двух разных гладких направлениях; ненулевой остаток
    # исключает только конкретный профиль, не всё действие.
    f=1-1/r
    n=s.sqrt(f)
    rows={}
    d=s.cancel(ct+8*F0/3)
    for name,b in (("geodesic_PG",-1/s.sqrt(r)),("maximal_twistfree",-1/r**2)):
        values={N:n,L:1/n,B:b,Np:s.diff(n,r),Bp:s.diff(b,r),
                FF:F0,aa:ca,dd:d}
        residual=s.factor(lhs.subs(values,simultaneous=True))
        at_two=s.simplify(residual.subs(r,2))
        vanishes=zero(residual)
        # Если вклад обоих квадратов и их первых вариаций исчезает,
        # Ricci-flat решение действительно удовлетворяет всему вакууму.
        all_zero=(zero(d) if name=="geodesic_PG" else zero(ca))
        rows[name]=dict(radial_residual_r2=str(at_two),radial_identity=vanishes,
                        full_vacuum="EXACT_TRAPPING_PROFILE" if all_zero else "NOT_ESTABLISHED")
    return dict(status="EXACT_TRAPPING_PROFILE" if any(x["full_vacuum"]=="EXACT_TRAPPING_PROFILE" for x in rows.values()) else "UNRESOLVED",
                profiles=rows,ca0=str(ca),d0=str(d),
                scope="Ненулевой остаток исключает профиль; нулевой весь квадратичный вклад даёт точный вакуум, но не историю образования горизонта.")


def nonlinear_stage(p, local, mass_sweep=(1e-8,0.4,1.2,2,5)):
    if local["verdict"] in ("REJECTED","UNRESOLVED"):
        return dict(status="SKIPPED_LOCAL")
    if local.get("branch") != "I014_double_constraint":
        return dict(status="UNRESOLVED_REGULAR_BRANCH", vacuum_variation=vacuum_variation(p),
                    reason="Проверены два точных вакуумных профиля; общая нелинейная эволюция регулярной ветви не решена.")
    try:
        F0,P0=vacuum_parameters(p)
        node=constraints_at_node(p)
    except (ValueError,TypeError,NotImplementedError) as exc:
        return dict(status="UNRESOLVED",reason=str(exc))
    result=dict(node=node,vacuum_variation=vacuum_variation(p))
    if node["W"]=="FAIL" or node["C"]=="FAIL":
        result["status"]="WEAK_SOURCE_OBSTRUCTION"
        return result
    # j=0 и совпадение конусов: точный общий класс I021, H>0 около вакуума.
    result["core_cases"]=[core_data(a,F0,P0) for a in mass_sweep]
    inner=solve_packet(1.25,1.65,2.0,p,-1)
    outer=solve_packet(2.4,2.8,2.0,p,1)
    result.update(packets=dict(inside=inner,outside=outer),vacuum_rays=ray_vacuum(),
                  status="TRAPPED_INITIAL_DATA",
                  nonlinear_mass_witness=(inner["status"]=="WITNESS" and outer["status"]=="WITNESS"),
                  global_escape="NOT_PROVED",
                  scope="I021: одно-конечные связанные данные; не доказательство образования горизонта из слабой звезды")
    return result


def evolve_reference(cells, amplitude, end=3.5):
    """Совместная сферическая эволюция Ψ и контрольных световых лучей.
    Используется RHS существующего автора, поля не замораживаются.
    Эта ветвь совпадает с областью соответствия; не решает произвольное A₂.
    """
    from scripts.совместный_сферический_коллапс import ConstrainedCollapse
    model=ConstrainedCollapse(cells=cells,outer=16,field_mass=0)
    state=model.initial_state(amplitude=amplitude,center=6,width=.9)
    target=7.0
    rays=np.array([4.5,5.5])
    n=4*cells
    initial=model.observe(state)

    def rhs(t,y):
        field=y[:n]
        ds=model.rhs(t,field)
        radial_scale,rate,_=model.constraints(field)
        velocities=rate/radial_scale
        if not np.all(np.isfinite(velocities)) or np.any(velocities<0):
            raise FloatingPointError("Не удалось определить наружную характеристику.")
        return np.r_[ds,np.interp(y[n:],model.radius,velocities)]

    def event(i):
        def cross(t,y):
            return y[n+i]-target
        cross.direction=1
        return cross

    try:
        sol=solve_ivp(rhs,(0,end),np.r_[state,rays],method="DOP853",
                      rtol=3e-6,atol=3e-8,max_step=model.dr/3,dense_output=True,
                      events=[event(0),event(1)])
        history=[model.observe(sol.sol(t)[:n]) for t in np.linspace(0,sol.t[-1],9)]
        displacement=sol.y[n:,-1]-rays
        return dict(cells=cells,amplitude=amplitude,completed=bool(sol.success),
                    time=float(sol.t[-1]),initial_compactness=initial["maximum_compactness"],
                    max_compactness=max(o["maximum_compactness"] for o in history),
                    min_rate=min(o["minimum_rate"] for o in history),
                    mass_error=max(abs(o["mass"]/initial["mass"]-1) for o in history),
                    charge_error=max(abs(o["charge"]/initial["charge"]-1) for o in history),
                    initial_momentum_residual=initial["momentum_constraint_residual"],
                    arrival_times=[float(e[0]) if len(e) else None for e in sol.t_events],
                    ray_displacement=displacement.tolist(),
                    scope="Конечный интервал; неприход до конца расчёта не означает горизонт.")
    except (FloatingPointError, ValueError, OverflowError, RuntimeError) as exc:
        return dict(cells=cells,amplitude=amplitude,completed=False,
                    error=str(exc),scope="Численная потеря продолжимости не означает горизонт.")


def evolving_reference_batch():
    rows=[evolve_reference(cells,a) for a in (.01,.07) for cells in (96,160)]
    comparisons=[]
    for a in (.01,.07):
        co,fi=[r for r in rows if r["amplitude"]==a]
        if co.get("completed") and fi.get("completed"):
            diff=[abs(x-y) for x,y in zip(co["ray_displacement"],fi["ray_displacement"])]
            arrivals=[abs(x-y) if x is not None and y is not None else None
                      for x,y in zip(co["arrival_times"],fi["arrival_times"])]
            comparisons.append(dict(amplitude=a,displacement_grid_difference=diff,
                                    arrival_time_grid_difference=arrivals))
    complete=all(x.get("completed") for x in rows)
    conserved=complete and all(x["mass_error"]<1e-3 and x["charge_error"]<1e-4 for x in rows)
    resolved=len(comparisons)==2 and all(max(x["displacement_grid_difference"])<.005 for x in comparisons)
    weak_reached=all(all(t is not None for t in x["arrival_times"]) for x in rows if x["amplitude"]==.01)
    return dict(rows=rows,comparisons=comparisons,
                numerical_check="PASS" if conserved and resolved and weak_reached else "CHECK",
                thresholds=dict(mass_relative=1e-3,charge_relative=1e-4, displacement_grid=.005),
                scope="Нелинейный сферический эталон автора. Допуски численные, не физическая граница причинности.")
