"""Совместные стационарные источники выбранного подкласса A₂.

Вариации N,β,η сохраняются до ограничения стационарной ветвью; dr=−4Fz.
Нормировка F∞=μ=1 — единицы расчёта. ξ и ε — параметры пробного
подкласса, а не выведенные постоянные гипотезы.
"""

import sympy as s
import numpy as np
from scipy.integrate import solve_bvp
from scipy.integrate import simpson, quad
from functools import lru_cache

@lru_cache(None)
def operator():
    r,nu,a,l,z,p,w,xi,eps=s.symbols('r nu a l z p w xi eps')
    ap,lp,pp=s.symbols('ap lp pp')
    q=s.Matrix([nu,a,l,z,p]); qp=s.Matrix([a,ap,lp,p,pp])
    def total(f):
        return s.diff(f,r)+(s.Matrix([f]).jacobian(q)*qp)[0]
    N=s.exp(nu); L=s.exp(l); F=1+xi*z*z/2; Fz=xi*z
    # Радиальная граница FR3 снята; общий множитель 4pi опущен.
    lag=2*N*F*(L+1/L)+4*r*F*N*a/L+4*r*N*Fz*p/L
    lag+=2*r*r*N*a*Fz*p/L+eps*F*r*r*N*a*a/L
    lag+=r*r*(-N*p*p/L+L*z*z*w*w/N-N*L*z*z)/2
    en=s.diff(lag,nu)-total(s.diff(lag,a))
    el=s.diff(lag,l)
    ez=s.diff(lag,z)-total(s.diff(lag,p))
    eq=s.Matrix([en,ez,total(el)])/(N*r*r)
    unknown=s.Matrix([ap,lp,pp])
    mat=eq.jacobian(unknown)
    rhs=-eq.subs(dict.fromkeys(unknown,0))
    args=(r,nu,a,l,z,p,w,xi,eps)
    fn=s.lambdify(args,list(mat)+list(rhs),'numpy',cse=True)
    constraint=s.lambdify(args,el/N,'numpy',cse=True)
    # Регулярный ряд a=A r, l=B r², p=P r при r->0.
    rr,A,B,P,nc,zc=s.symbols('rr A B P nc zc')
    repl={r:rr,nu:nc+A*rr**2/2,a:A*rr,l:B*rr**2,
          z:zc+P*rr**2/2,p:P*rr,ap:A,lp:2*B*rr,pp:P}
    center=s.Matrix([s.limit(f.subs(repl),rr,0) for f in (en/(N*r*r),ez/(N*r*r),el/(N*r*r))])
    cm=center.jacobian([A,B,P]); cr=-center.subs({A:0,B:0,P:0})
    cf=s.lambdify((nc,zc,w,xi,eps),list(cm)+list(cr),'numpy',cse=True)
    # Независимая угловая вариация до подстановки R=r, R'=1.
    R,Rp=s.symbols('R Rp')
    generic=2*N*F*L+2*N*F*Rp**2/L+4*F*R*Rp*N*a/L
    generic+=4*N*Fz*p*R*Rp/L+2*R**2*N*a*Fz*p/L
    generic+=eps*F*R**2*N*a*a/L
    generic+=R**2*(-N*p*p/L+L*z*z*w*w/N-N*L*z*z)/2
    angular=s.diff(generic,R).subs({R:r,Rp:1})
    angular-=total(s.diff(generic,Rp).subs({R:r,Rp:1}))
    angular_fn=s.lambdify(args+(ap,lp,pp),angular/(N*r),'numpy',cse=True)
    k,t=s.symbols('k t')
    relative=eq.subs({p:z*k,pp:z*t},simultaneous=True)
    relative[1]=s.cancel(relative[1]/z)
    unknown=s.Matrix([ap,lp,t])
    rm=relative.jacobian(unknown)
    rr=-relative.subs(dict.fromkeys(unknown,0))
    relative_fn=s.lambdify((r,nu,a,l,z,k,w,xi,eps),list(rm)+list(rr),
                           'numpy',cse=True)
    return fn,constraint,cf,angular_fn,relative_fn

def evaluate(items,shape):
    return np.array([np.broadcast_to(v,shape) for v in items])

def center(nc,zc,w,xi,eps):
    v=np.asarray(operator()[2](nc,zc,w,xi,eps),float)
    return np.linalg.solve(v[:9].reshape(3,3),v[9:])

def equations(r,y,w,xi,eps,relative_amplitude=False):
    # Расширенная точность предотвращает потерю центральных O(r²)-членов.
    amplitude=y[3]
    scaled=np.all(amplitude>0)
    physical=y.copy()
    if scaled:
        physical[4]/=amplitude
    extended=[np.asarray(value,dtype=np.longdouble) for value in (r,*physical)]
    function=operator()[4] if scaled else operator()[0]
    v=evaluate(function(*extended,w,xi,eps),r.shape).astype(float)
    mat=v[:9].T.reshape(-1,3,3); rhs=v[9:].T
    sol=np.linalg.solve(mat,rhs).T
    if scaled and not relative_amplitude:
        sol[2]*=amplitude
    return np.array([y[1],sol[0],sol[1],y[4],sol[2]])

class SourceSolution:
    """Обратное преобразование log z к физическим z,z' без потери хвоста."""

    def __init__(self,result):
        self.raw=result

    def __getattr__(self,name):
        return getattr(self.raw,name)

    @property
    def y(self):
        return self.sol(self.x)

    def sol(self,r,order=0):
        values=self.raw.sol(r).copy()
        z=np.exp(values[3]); k=values[4]
        if order==0:
            values[3]=z; values[4]=z*k
        elif order==1:
            values=self.raw.sol(r,1).copy()
            values[3]=z*k; values[4]=z*(k*k+values[4])
        else:
            raise ValueError('Поддержаны значения и первая производная.')
        return values


def solve(zc=.2,xi=.1,eps=1e-8,outer=100,tol=2e-7,previous=None,inner=None):
    if inner is None:
        estimate=np.exp(previous.y[0,0]) if previous is not None else 1.
        inner=max(1e-5,min(1e-3,1e-3*estimate))
    grid=np.unique(np.r_[np.linspace(inner,outer,650),np.geomspace(inner,2,100)])
    if previous is not None:
        retained=previous.x[::3]
        grid=np.unique(np.r_[grid,retained[(retained>=inner)&(retained<=outer)]])
    # Почти совпадающие старые и новые узлы портят разностный якобиан.
    merged=[grid[0]]
    for value in grid[1:-1]:
        if value-merged[-1]>1e-8+1e-6*value:
            merged.append(value)
    if outer-merged[-1]<1e-8+1e-6*outer:
        merged[-1]=outer
    else:
        merged.append(outer)
    grid=np.asarray(merged)
    if previous is None:
        h=1/(1+(grid/5)**2)
        length=np.sqrt(grid*grid+25)
        y=np.array([-.1*h,.2*grid/25*h*h,.04*(grid/5)**2*h*h,
                    np.log(zc)-.3*(length-5),-.3*grid/length])
        freq=.95
    else:
        y=previous.raw.sol(grid).copy(); freq=previous.p[0]
        outside=grid>previous.x[-1]
        if np.any(outside):
            edge=previous.x[-1]; old=previous.y[:,-1]
            mass,norm=vacuum_charge(edge,old[0],old[1],eps)
            rad=grid[outside]; decay=np.sqrt(max(1-freq*freq,1e-10))
            y[0,outside]=norm-mass/rad; y[1,outside]=mass/rad**2
            y[2,outside]=mass/rad
            y[3,outside]=np.log(old[3])-decay*(rad-edge)-np.log(rad/edge)
            y[4,outside]=-decay-1/rad
    def rhs(r,state,param):
        physical=state.copy(); z=np.exp(state[3]); k=state[4]
        physical[3]=z; physical[4]=z*k
        out=equations(r,physical,param[0],xi,eps,relative_amplitude=True)
        out[3]=k; out[4]-=k*k
        return out
    def bc(left,right,param):
        w=param[0]
        A,B,P=center(left[0],zc,w,xi,eps)
        decay=np.sqrt(max(1-w*w,1e-10))
        return np.array([left[1]-A*inner,left[2]-B*inner**2,
                         left[3]-np.log(zc+P*inner**2/2),
                         left[4]-P*inner/(zc+P*inner**2/2),
                         right[0]+outer*right[1],
                         right[4]+decay+1/outer])
    return SourceSolution(solve_bvp(rhs,bc,grid,y,p=[freq],tol=tol,max_nodes=12000))

def vacuum_charge(radius,nu,a,eps):
    t=radius*a
    denominator=lambda x:1+2*x+eps*x*x/2
    correction=quad(lambda x:(2+eps*x/2)/denominator(x),0,t)[0]
    mass=radius*t*np.exp(-correction)
    nuinf=nu+quad(lambda x:1/denominator(x),0,t)[0]
    return mass,nuinf

def summary(result,xi,eps):
    r=result.x; y=result.y; w=result.p[0]; outer=r[-1]
    al,nuinf=vacuum_charge(outer,y[0,-1],y[1,-1],eps)
    an=-al
    energy=4*np.pi*(4-2*eps)*al
    Q=4*np.pi*simpson(r*r*np.exp(y[2]-y[0])*y[3]**2*w,x=r)
    constraint=operator()[1](r,*y,w,xi,eps)
    A,B,P=center(y[0,0],y[3,0],w,xi,eps)
    central_z=y[3,0]-P*r[0]**2/2
    central_nu=y[0,0]-A*r[0]**2/2
    return dict(zc=float(central_z),omega=float(w*np.exp(-nuinf)),
                lapse_min=float(np.exp(min(np.min(y[0]),central_nu)-nuinf)),energy=float(energy),
                charge=float(Q),aL=float(al),aN=float(an),nuinf=float(nuinf),
                compactness=float(np.max(1-np.exp(-2*y[2]))),
                boundary_defect=float(np.max(np.abs(constraint)/(1+r*r))),
                ode_defect=float(np.max(result.rms_residuals)),
                nodes=int(r.size),
                z_outer=float(y[3,-1]))

if __name__=='__main__':
    result=solve()
    print(result.success,result.message,result.p,result.y[:,0],result.y[:,-1])
    print('defect',np.max(result.rms_residuals))
