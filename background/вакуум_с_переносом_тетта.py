"""Стационарный сферический вакуум существующего действия с переносом.

N=e^ν, L=e^λ, v=βL/N. Нормированное направление n=Ndt сохраняется.
Варьируются N,L,β; уравнение направления проверяется отдельно.
Единицы: F∞=1; ca=2ε, C=cϑ+8/3=−2ε/(1−2ε).
"""

from functools import lru_cache
import numpy as np
import sympy as s
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root


@lru_cache(None)
def vacuum_operator():
    r,a,l,v,j,e=s.symbols('r a l v j eps',real=True)
    ap,lp,jp=s.symbols('ap lp jp'); L=s.exp(l); C=-2*e/(1-2*e)
    density=2*(L+1/L)+4*r*a/L
    density+=(-4*r*v*(a*v+j)-2*v*v+C*r*r*(a*v+j+2*v/r)**2/2+e*r*r*a*a)/L
    variables=s.Matrix([a,l,v,j]); derivatives=s.Matrix([ap,lp,j,jp])
    def total(expr):
        return s.diff(expr,r)+(s.Matrix([expr]).jacobian(variables)*derivatives)[0]
    en=s.factor(density-a*s.diff(density,a)-total(s.diff(density,a)))
    ev=s.factor(s.diff(density,v)-a*s.diff(density,j)-total(s.diff(density,j)))
    el=s.factor(s.diff(density,l))
    H=s.symbols('H',positive=True)
    constraint=s.factor(el*L).subs(s.exp(2*l),H)
    hs=s.solve(constraint,H)[0]
    dl=(s.diff(hs,r)+s.diff(hs,a)*ap+s.diff(hs,v)*j+s.diff(hs,j)*jp)/(2*hs)
    eq=s.Matrix([s.factor(x*L).subs(s.exp(2*l),H).subs(lp,dl).subs(H,hs)
                 for x in (en,ev/e)]).applyfunc(s.factor)
    unknown=s.Matrix([ap,jp]); M=eq.jacobian(unknown).applyfunc(s.factor)
    rhs=(-eq.subs(dict.fromkeys(unknown,0))).applyfunc(s.factor)
    args=(r,a,v,j,e)
    fn=s.lambdify(args,list(M)+list(rhs)+[hs],'numpy',cse=True)
    slope=s.lambdify(args+(ap,jp),dl,'numpy',cse=True)
    # Полная направленная вариация, не вытекающая из одного выбора η=0.
    zeta=a/L; k1=-(a*v+j)/L; tau=-(a*v+j+2*v/r)/L
    eta_first=2*e*zeta*k1+C*tau*(zeta+2/(L*r))
    eta_flux=r*r*(C*tau-v*2*e*zeta)
    eta_eq=r*r*L*eta_first-total(eta_flux)-a*eta_flux
    eta=s.lambdify((r,a,l,v,j,e,ap,lp,jp),eta_eq/e,'numpy',cse=True)
    return dict(variables=args,M=M,rhs=rhs,hs=hs,fn=fn,slope=slope,eta=eta,
                determinant=s.factor(M.det()),density=density)


def coefficients(r,a,v,j,eps,complex_values=False):
    dtype=np.clongdouble if complex_values else np.longdouble
    values=[dtype(x) for x in (r,a,v,j,eps)]
    return np.asarray(vacuum_operator()['fn'](*values),dtype=dtype)


def horizon_data(j,eps):
    qa=2*eps*(eps-1); qb=6*eps*j-4*eps-4*j
    qc=(3*eps-2)*j*j-4*eps*j+4*eps-4
    a=-2*qc/(qb+np.sqrt(qb*qb-4*qa*qc))
    values=coefficients(1,a,1,j,eps).astype(float)
    M=values[:4].reshape(2,2); rhs=values[4:6]; H=values[6]
    left=np.linalg.svd(M)[0][:,-1]
    point=[1.,a,1.,j]; derivatives=[]
    for index in range(4):
        shifted=point.copy(); shifted[index]+=1e-20j
        derivatives.append(np.imag(coefficients(*shifted,eps,complex_values=True)[:6])/1e-20)
    derivatives=np.asarray(derivatives,float)
    row=np.argmax(np.linalg.norm(M,axis=1))
    def residual(unknown):
        ap,jp=unknown
        der=derivatives[0]+derivatives[1]*ap+derivatives[2]*j+derivatives[3]*jp
        return [(M@unknown-rhs)[row],left@(der[:4].reshape(2,2)@unknown-der[4:])]
    solution=root(residual,[-2*a,3*j*j],tol=1e-10)
    if np.linalg.norm(residual(solution.x))>1e-6 or H<=0:
        raise ValueError('Не выполнены условия регулярного ряда границы.')
    return a,H,solution.x


def shoot(j,eps=1e-8,end=100.,step=1e-5,minimum=None,tolerance=2e-8):
    a,H,(ap,jp)=horizon_data(j,eps)
    sign=-1 if minimum is not None else 1; dr=sign*step
    initial=[a*dr+ap*dr*dr/2,a+ap*dr,1+j*dr+jp*dr*dr/2,j+jp*dr]
    calls=[0]
    def ode(rad,y):
        calls[0]+=1
        if calls[0]>18000:
            raise RuntimeError('Численный предел пробного шага вакуумного решения.')
        nu,a,v,j=y; val=coefficients(rad,a,v,j,eps).astype(float)
        if val[6]<=0:
            raise ValueError('Нарушена положительность пространственного блока Θ.')
        aj=np.linalg.solve(val[:4].reshape(2,2),val[4:6])
        return [a,aj[0],j,aj[1]]
    def zero(rad,y):
        return y[2]
    def turn(rad,y):
        return y[3]
    zero.terminal=True; zero.direction=-1
    turn.terminal=True; turn.direction=1
    target=minimum if minimum is not None else end
    events=None if minimum is not None else (zero,turn)
    return solve_ivp(ode,(1+dr,target),initial,rtol=tolerance,atol=tolerance/100,
                     max_step=.5,dense_output=True,events=events)


def solve_vacuum(eps=1e-8,end=100.,step=1e-5,tolerance=2e-8,*,slope_bracket=(-4.5,-4.)):
    def tail(rad,a,v):
        mass=rad*rad*a; charge=rad*rad*v
        d=(7+eps)/5; f=(392+131*eps)/180
        for _ in range(12):
            t=mass/rad
            series=1+t+d*t*t+f*t**3
            charge=rad*rad*v/series
            a4=(8+4*eps/3)*mass**4+4*charge**2/(eps-2)
            mass=rad*rad*a-2*mass*mass/rad-(4+eps/4)*mass**3/rad**2-a4/rad**3
        t=mass/rad; series=1+t+d*t*t+f*t**3
        ratio=(t+2*d*t*t+3*f*t**3)/series
        return ratio,mass,charge
    def mismatch(j):
        result=shoot(j,eps,end,step,tolerance=tolerance)
        if not result.success:
            raise RuntimeError(result.message)
        rad=result.t[-1]; a,v,slope=result.y[1:,-1]
        correction=tail(rad,a,v)[0] if rad>=end*.999 else 0.
        return rad*slope+(2+correction)*v
    j=brentq(mismatch,*slope_bracket,xtol=2e-12)
    result=shoot(j,eps,end,step,tolerance=tolerance)
    inside=shoot(j,eps,step=step,minimum=.9,tolerance=tolerance)
    a,H,derivatives=horizon_data(j,eps)
    radii=np.linspace(end/2,end,80); values=result.sol(radii)
    hvalues=np.array([float(coefficients(rad,*state[1:],eps)[6])
                      for rad,state in zip(radii,values.T)])
    nc=np.polynomial.polynomial.polyfit(1/radii,values[0],4)
    lc=np.polynomial.polynomial.polyfit(1/radii,np.sqrt(hvalues),4)
    nuinf=nc[0]
    return dict(j=j,a_h=a,L_h=np.sqrt(H),N_h=float(np.exp(-nuinf)),
                nuinf=nuinf,outside=result,inside=inside,eps=eps,
                aL=float(lc[1]),aN=float(nc[1]),
                energy=float(16*np.pi*lc[1]+8*np.pi*eps*nc[1]),
                asymptotic_charge=tail(end,*result.y[1:3,-1])[2])


def vacuum_clock_and_residual(solution,r,xi=.1):
    """Полный линейный процесс Ψ в вакууме: отклик Θ начинается с |Ψ|².

    Учтено исходное смешение (dr+4Fz)θ mz, а не только F Rg.
    Не предполагается замороженный ненулевой материальный фон.
    """
    q=solution; eps=q['eps']; raw=q['inside'] if r<1 else q['outside']
    nu,a,v,j=raw.sol(r)
    data=coefficients(r,a,v,j,eps).astype(float)
    ap,jp=np.linalg.solve(data[:4].reshape(2,2),data[4:6])
    L=np.sqrt(data[6]); lp=vacuum_operator()['slope'](r,a,v,j,eps,ap,jp)
    f=1-v*v; fp=-2*v*j
    curvature2=-2/L**2*(f*(ap+a*a-a*lp)-j*j-v*jp-(3*a-lp)*v*j)
    boxr=((a-lp)*f+fp)/L**2
    curvature=curvature2+2*(1-f/L**2)/r**2-4*boxr/r
    theta=-(a*v+j+2*v/r)/L
    theta_prime=-(ap*v+a*j+jp+2*j/r-2*v/r**2)/L-theta*lp
    gamma=curvature+eps*(a/L)**2+eps/(1-2*eps)*(theta*theta-2*v*theta_prime/L)
    eta=vacuum_operator()['eta'](r,a,np.log(L),v,j,eps,ap,lp,jp)
    N=np.exp(nu-q['nuinf'])
    return dict(N=float(N),L=float(L),v=float(v),
                stationary_clock_squared=float(N*N*(1-v)*(1+v)),
                outgoing=float(N*(1-v)/L),mass_squared=float(1-xi*gamma),
                direction_residual=float(eta))
