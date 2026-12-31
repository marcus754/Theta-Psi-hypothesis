"""I026: проверка главного символа на локальных решениях полных
стационарных сферических уравнений класса I025.

Никакой подстановки готовой метрики. Из одного действия варьируются ход N,
радиальная геометрия L, направление B и амплитуда Ψ. Фаза ωt. Проверка
локального решения ≠ достижимость из регулярной звезды при коллапсе.
"""
from functools import lru_cache
import math

import numpy as np
from scipy.integrate import solve_ivp
import sympy as s

from вакуумный_отклик import K,A,principal


@lru_cache(maxsize=1)
def geometry():
    # Независимые переменные r, N, B, R, N', B', R', L.
    r,N,B,R,u,v,w,L,F,om,m=s.symbols("r N B R u v w L F om m",real=True)
    x=(r,N,B,R,u,v,w,L)
    E=s.sqrt(N*N+B*B)
    volume=N*L*r*r
    k=(v+2*B/r)/(N*L)
    a=(N*u+B*v)/(E*N*L)
    # Минимальное комплексное Ψ, квадрат нормы = R².
    base=2*F*N*(L+1/L)+4*F*r*u/L
    base+=volume*((om*om/N**2-m*m)*R*R-w*w/L**2)/2
    def pack(y):
        return (y,list(s.derive_by_array(y,x)),s.hessian(y,x))
    return s.lambdify((*x,F,om,m),[pack(q) for q in (base,volume,k,a)],
                      modules="numpy",cse=True)


class Stationary:
    """Невырожденная локальная ОДУ из стационарной вариации."""
    def __init__(self,p,F=1.,omega=.15,mass=.2):
        self.F,self.omega,self.mass=float(F),float(omega),float(mass)
        self.p=s.lambdify((K,A),(p,list(s.derive_by_array(p,(K,A))),
                                 s.hessian(p,(K,A))),"numpy",cse=True)
        _,_,coef=principal(p,s.Rational(str(F)))
        self.coef=None if coef is None else s.lambdify((K,A),coef,"numpy",cse=True)

    def variational(self,r,y):
        N,B,R,u,v,w,L=y
        if min(N,L,r)<=0 or not np.all(np.isfinite(y)):
            raise ValueError("Вне регулярной стационарной карты")
        # Цепное правило для P(K,A) с точными символьными производными.
        res=geometry()(r,*y,self.F,self.omega,self.mass)
        def unpack(row):
            return float(row[0]),np.asarray(row[1],float),np.asarray(row[2],float)
        base,bg,bh=unpack(res[0])
        vol,vg,vh=unpack(res[1])
        k,kg,kh=unpack(res[2])
        a,ag,ah=unpack(res[3])
        p,pg,ph=self.p(k,a)
        J=np.stack([kg,ag])
        dp=np.asarray(pg)@J
        hp=J.T@np.asarray(ph)@J+pg[0]*kh+pg[1]*ah
        grad=bg+vg*p+vol*dp
        hess=bh+vh*p+np.outer(vg,dp)+np.outer(dp,vg)+vol*hp
        return base+vol*p,grad,hess,k,a

    def initial(self,r,N,B,k,a,R=0.,w=0.):
        """Алгебраическая радиальная связь I_L=0, не назначенный L."""
        F,om,m=self.F,self.omega,self.mass
        E=math.hypot(N,B)
        p,pg,_=self.p(k,a)
        coeff=(2*F*N+N*r*r*(p-pg[0]*k-pg[1]*a
                               +(om*om/N**2-m*m)*R*R/2),
               -4*F*r*(E*a-B*k),
               -2*F*N-8*F*B*B/N+N*r*r*w*w/2)
        roots=np.roots(coeff)
        valid=[float(x.real) for x in roots if abs(x.imag)<1e-12 and x.real>0]
        if not valid:
            raise ValueError("Нет положительной ветви L в этой карте")
        # Для слабых продольных данных единственный положительный корень.
        L=min(valid,key=lambda x:abs(x-1))
        v=N*L*k-2*B/r
        u=(E*N*L*a-B*v)/N
        y=np.array([N,B,R,u,v,w,L])
        _,g,_,kk,aa=self.variational(r,y)
        if abs(g[7])>1e-9*(1+abs(coeff[0])+abs(coeff[1])+abs(coeff[2])):
            raise ValueError("Невязка начальной связи")
        if not np.allclose((kk,aa),(k,a),rtol=1e-9,atol=1e-11):
            raise ValueError("Неверное восстановление начальных инвариантов")
        return y

    def rhs(self,r,y):
        _,g,h,_,_=self.variational(r,y)
        # q=(N,B,R), q'=(u,v,w), L алгебраична.
        # d I_q'/dr=I_q, d I_L/dr=0. Последнее сохраняет исходную
        # связь при интегрировании; сама связь контролируется независимо.
        velocity=y[3:6]
        M=h[4:8,4:8]
        rhs=np.r_[g[1:4]-h[4:7,0]-h[4:7,1:4]@velocity,
                  -h[7,0]-h[7,1:4]@velocity]
        sv=np.linalg.svd(M,compute_uv=False)
        if sv[-1]<=1e-13*sv[0]:
            raise ValueError("Вырождение стационарных связей")
        return np.r_[velocity,np.linalg.solve(M,rhs)]

    def characteristics(self,r,y):
        _,_,_,k,a=self.variational(r,y)
        if self.coef is None:
            return dict(K=k,A=a,status="DEGENERATE")
        C,D,G=map(float,self.coef(k,a))
        if not np.all(np.isfinite([C,D,G])) or abs(C)<1e-12:
            return dict(K=k,A=a,status="DEGENERATE")
        disc=D*D-C*G
        speeds=None if disc<0 else sorted([(D-math.sqrt(disc))/C,
                                           (D+math.sqrt(disc))/C])
        return dict(K=k,A=a,C=C,D=D,G=G,speeds=speeds,
                    positive_energy=bool(C>0 and G<0),
                    superluminal=bool(speeds and max(map(abs,speeds))>1+1e-6),
                    status="REAL" if speeds else "NO_REAL_ROOTS")

    def check_segment(self,r,y):
        """Два решения на одном конечном интервале, проверка производных
        независимой центральной разностью на плотном выводе."""
        # Масштаб интервала от решения самого стационарного уравнения.
        d=self.rhs(r,y)
        scale=np.array([1.,1.,.01,.05,.05,.01,1.])
        h=min(.05*r,.12/max(1e-10,np.max(np.abs(d)/scale)))
        if h<1e-8*r:
            raise ValueError("Доступный интервал слишком мал")
        def integrate(tol):
            calls=0
            def bounded_rhs(t,yy):
                nonlocal calls
                calls+=1
                if calls>2500:
                    raise ValueError("Превышен лимит вычислений стационарной ОДУ")
                return self.rhs(t,yy)
            back=solve_ivp(bounded_rhs,(r,r-h),y,rtol=tol,
                           atol=tol*.001,max_step=h/8)
            if not back.success:
                raise ValueError("Не удалось продолжить решение внутрь")
            return solve_ivp(bounded_rhs,(r-h,r+h),back.y[:,-1],
                             rtol=tol,atol=tol*.001,max_step=h/12,
                             dense_output=True)
        sol0,sol=integrate(2e-7),integrate(2e-10)
        if not (sol0.success and sol.success):
            raise ValueError("Не удалось продолжить стационарное решение")
        nodes=np.linspace(r-.8*h,r+.8*h,9)
        error=np.max(np.abs(sol.sol(nodes)-sol0.sol(nodes)))
        init_error=np.max(np.abs(sol.sol(r)-y))
        cons=0.; eq=0.; theta_min=float("inf"); rank_margin=1.
        eps=h*1e-3
        for t in nodes:
            yy=sol.sol(t)
            _,g,hh,_,_=self.variational(t,yy)
            N,B,R,u,v,w,L=yy
            E=math.hypot(N,B)
            n=np.array([E,-L*B/N])
            # g_tt=-N², m^t=E/N², m^r=B/(NL).
            effective=np.diag([-N*N,L*L])+2*np.outer(n,n)
            theta_min=min(theta_min,float(np.min(np.linalg.eigvalsh(effective))))
            sv=np.linalg.svd(hh[4:8,4:8],compute_uv=False)
            rank_margin=min(rank_margin,float(sv[-1]/sv[0]))
            cons=max(cons,abs(g[7])/(1+np.max(np.abs(g))))
            # Не подставляем RHS в те же уравнения при проверке:
            # d/d r вычислено из двух независимо оценённых градиентов I.
            _,gp,_,_,_=self.variational(t+eps,sol.sol(t+eps))
            _,gm,_,_,_=self.variational(t-eps,sol.sol(t-eps))
            der=(gp[4:7]-gm[4:7])/(2*eps)
            eq=max(eq,float(np.max(np.abs(der-g[1:4]))/
                             (1+np.max(np.abs(der))+np.max(np.abs(g[1:4])))))
        char=self.characteristics(r,sol.sol(r))
        valid=bool(error<2e-5 and init_error<2e-6 and cons<1e-7 and eq<2e-4 and theta_min>0 and rank_margin>1e-13)
        return dict(status="LOCAL_SOLUTION" if valid else "UNRESOLVED_NUMERIC",
                    r=r,interval=[r-h,r+h],initial=list(map(float,y)),
                    refinement_error=float(error),initial_error=float(init_error),
                    constraint_residual=float(cons),equations_residual=eq,
                    theta_radial_min_eigenvalue=theta_min,
                    stationary_matrix_min_relative_singular_value=rank_margin,
                    center_characteristics=char,
                    global_regular_collapse="NOT_TESTED")


def verify(p):
    model=Stationary(p)
    if model.coef is None:
        return dict(status="DEGENERATE_UNRESOLVED",solutions=[])
    rows=[]
    # Сначала сжимающееся направление K<0, затем резервные локальные
    # данные: не объявляем семейство исключённым по одной неудаче ОДУ.
    for label,material in [("vacuum",{}),("coupled",dict(R=.01,w=.001))]:
        attempts=[]
        for k,a,B in [(-.01,.005,-.3),(.01,.005,-.05),(.01,.005,-.3)]:
            params=dict(r=5.,N=.8,B=B,k=k,a=a,**material)
            try:
                result=model.check_segment(params["r"],model.initial(**params))
            except (ArithmeticError,ValueError,np.linalg.LinAlgError) as exc:
                result=dict(status="UNRESOLVED",reason=str(exc))
            attempts.append(dict(K=k,A=a,B=B,status=result["status"],
                                 reason=result.get("reason")))
            if result["status"]=="LOCAL_SOLUTION":
                break
        rows.append(dict(case=label,attempts=attempts,**result))
    passed=[q for q in rows if q["status"]=="LOCAL_SOLUTION"]
    return dict(status="LOCAL_WITNESS" if passed else "UNRESOLVED",
                solutions=rows,global_reachability="NOT_TESTED")
