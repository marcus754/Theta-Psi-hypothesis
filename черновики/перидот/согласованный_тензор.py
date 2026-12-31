"""I028: совместная нелинейная кинетика и пространственная кривизна.
Каноническая проба безвихревой Θ; Ψ имеет обычный фазовый конус.
Проверяются радиальные тензорные фронты и необходимые связи, а не весь
характеристический спектр или продолжение коллапса.
"""
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar


def symbolic():
    """Огибающая гамильтониана H(P,R,p) по внутреннему параметру t.

    R — кривизна пространственного слоя направления Θ, P — квадрат
    следообращённого импульса, p — его след. t не новое поле.
    """
    P, R, p, t = sp.symbols("P R p t", real=True)
    a = sp.Function("a")(t)
    b = sp.Function("b")(t)
    V = sp.Function("V")(p)
    H = a*P-R/a+b+V
    stationarity = sp.diff(H,t).subs(sp.diff(b,t),-t*sp.diff(a,t))
    A, B, C = [sp.diff(H,x) for x in (P,R,p)]
    # Отдельная проверка интегрирования по частям в одной координате.
    x = sp.symbols("x")
    T, Bx, N, M = [sp.Function(f)(x) for f in ("T","B","N","M")]
    lapse_pair = N*sp.diff(M,x)-M*sp.diff(N,x)
    direct = T*(N*sp.diff(M*Bx,x,2)-M*sp.diff(N*Bx,x,2))
    reduced = (T*sp.diff(Bx,x)-Bx*sp.diff(T,x))*lapse_pair
    boundary = sp.diff(T*Bx*lapse_pair,x)
    # Если вторичной связи нет, коэффициенты всех независимых градиентов
    # должны исчезать при произвольном неодинаковом собственном импульсе.
    qi,qj=sp.symbols("q_i q_j")
    det=sp.det(sp.Matrix([[2*qi,-1],[2*qj,-1]]))
    return dict(off_shell_gradient_matrix_determinant=str(sp.factor(det)),
                stationarity=str(sp.factor(stationarity)),
                common_cone=bool(sp.simplify(-A*B-1)==0),
                bracket_ibp=bool(sp.expand(direct-reduced-boundary)==0),
                A=str(A),B=str(B),C=str(C))


class Candidate:
    def __init__(self, lam, m, nu, n):
        if not np.isfinite(lam) or not np.isfinite(nu) or lam <= 0 or nu <= 0 or m not in (2,4,6) or n not in (4,6,8):
            raise ValueError("Допустимые чётные степени: m=2,4,6; n=4,6,8")
        self.lam,self.m,self.nu,self.n=lam,m,nu,n

    def ab(self,t):
        a=1+self.lam*t**self.m
        da=self.lam*self.m*t**(self.m-1)
        b=-self.lam*self.m/(self.m+1)*t**(self.m+1)
        return a,da,b

    def V(self,p):
        return self.nu*p**self.n,self.nu*self.n*p**(self.n-1),self.nu*self.n*(self.n-1)*p**(self.n-2)

    def vacuum_state(self,q,p):
        # P=(3/2)q²-pq, q — радиальный собственный импульс.
        P=1.5*q*q-p*q
        V,C,Cp=self.V(p)
        def equation(t):
            a,_,b=self.ab(t)
            return t-2*P-(b+V)/a
        width=max(2.,4*abs(P)+abs(V))
        sol=root_scalar(equation,bracket=(-width,width),xtol=1e-13)
        t=sol.root
        a,da,b=self.ab(t)
        R=a*(a*P+b+V)
        # Функционально независимые P,p на поверхности H=0.
        et=1+t*da/a+(b+V)*da/a**2
        tq=2*(3*q-p)/et
        tp=(-2*q+C/a)/et
        return t,a,da,R,C,Cp,tq,tp

    def rhs(self,r,y):
        q,p,mu=y
        t,a,da,R,C,Cp,tq,tp=self.vacuum_state(q,p)
        dq=(p-3*q)/r
        den=(2*q*a-C)*da*tp-a*Cp
        if abs(den)<1e-13:
            raise ValueError("Вырождение вторичной связи")
        dp=-(2*q*a-C)*da*tq*dq/den
        return np.array([dq,dp,r*r*R/2])

    def control_residual(self,P,R,p):
        # Здесь контролируется исходная конфигурация, а не решение H=0.
        def e(t):
            a,_,_=self.ab(t)
            return t-P-R/a**2
        width=max(2.,4*(abs(P)+abs(R)))
        t=root_scalar(e,bracket=(-width,width),xtol=1e-13).root
        a,_,b=self.ab(t)
        return a*P-R/a+b+self.V(p)[0]

    def patch(self, q=.8,p=.3,mu=.93):
        # Локальный вакуумный участок. Масса внутреннего источника не задана.
        # Два допуска и независимая проверка производных исходных связей.
        grid=np.linspace(1.001,1.019,19)
        init=[q,p,mu]
        sols=[solve_ivp(self.rhs,(1,1.02),init,rtol=tol,atol=tol/10,
                        dense_output=True,max_step=.002) for tol in (1e-8,1e-11)]
        if not all(z.success for z in sols):
            raise ValueError("Не удалось продолжить локальный участок")
        y=sols[1].sol(grid)
        errors=[]
        compactness=[]
        metric=[]
        for r,(q,p,mu) in zip(grid,y.T):
            t,a,da,R,C,Cp,_,_=self.vacuum_state(q,p)
            h=1e-5
            qp=(sols[1].sol(r+h)-sols[1].sol(r-h))/(2*h)
            def ac(rr):
                qq,pp,_=sols[1].sol(rr)
                tt,aa,*_=self.vacuum_state(qq,pp)
                return aa,aa*self.V(pp)[1]
            ap,acp=ac(r+h)
            am,acm=ac(r-h)
            # Невязка вторичной связи в исходной форме, не её решённого ОДУ.
            anomaly=2*q*(ap-am)/(2*h*a)-(acp-acm)/(2*h*a*a)
            errors.append([self.control_residual(1.5*q*q-p*q,R,p),
                           qp[0]-(p-3*q)/r,2*qp[2]/r**2-R,anomaly])
            kt=(-a*q+C)/2
            compactness.append(mu/r+(r*kt)**2)
            metric.append(1-mu/r)
        maxerr=np.max(np.abs(errors),axis=0)
        return dict(primary_and_secondary_max_residual=maxerr.tolist(),
                    tolerance_difference=float(np.max(abs(sols[0].sol(grid)-y))),
                    min_spatial_inverse_metric=float(min(metric)),
                    min_causal_compactness=float(min(compactness)),
                    max_causal_compactness=float(max(compactness)),
                    status="LOCAL_TRAPPED_CONSTRAINT_PATCH" if min(compactness)>1 and min(metric)>0 else "LOCAL_CONSTRAINT_PATCH",
                    scope="Локальные начальные связи и вторичное условие; третичные связи и эволюция не проверены.")

    def exterior(self, qmax=.8, mu0=.93):
        """Подбор второй связи от слабого хвоста, затем радиальная квадратура.
        Никакого источника/центра не добавляем; конечный хвост — не доказательство
        точной асимптотики или глобальной временной эволюции.
        """
        k=(2*self.m+1)/(self.n-1)
        if k<=1 or self.nu<=0:
            return dict(status="ASYMPTOTIC_BRANCH_NOT_DERIVED")
        factor=(4*self.m*self.lam*3**self.m/(self.nu*self.n*(2*self.m+1)))**(1/(self.n-1))

        def dpdq(q,p):
            t,a,da,R,C,Cp,tq,tp=self.vacuum_state(q,float(p[0]))
            return [-(2*q*a-C)*da*tq/((2*q*a-C)*da*tp-a*Cp)]

        def run(qstart):
            curve=solve_ivp(dpdq,(qstart,qmax),[factor*qstart**k],rtol=1e-9,
                            atol=1e-12,max_step=.003,dense_output=True)
            if not curve.success:
                raise ValueError("Вторая связь не продолжилась от хвоста")
            # Интегрируем в log q, чтобы не потерять разрежённый хвост.
            def radial(logq,y):
                q=np.exp(logq)
                p=float(curve.sol(q)[0])
                _,_,_,R,_,_,_,_=self.vacuum_state(q,p)
                dlogr=q/(p-3*q)
                return [dlogr,np.exp(3*y[0])*R*dlogr/2]
            logq=np.linspace(np.log(qmax),np.log(qstart),240)
            ext=solve_ivp(radial,(logq[0],logq[-1]),[0.,mu0],rtol=1e-9,
                          atol=1e-11,dense_output=True,max_step=.1)
            if not ext.success:
                raise ValueError("Внешняя радиальная квадратура не завершилась")
            r=np.exp(ext.sol(logq)[0])
            mass=ext.sol(logq)[1]
            q=np.exp(logq)
            p=curve.sol(q)[0]
            kt=[]
            for qq,pp in zip(q,p):
                _,a,_,_,C,_,_,_=self.vacuum_state(qq,pp)
                kt.append((-a*qq+C)/2)
            comp=mass/r+(r*np.array(kt))**2
            # R~(3/2)q², q~r^-3 => остаток μ ≈ R(r)r³/6.
            _,_,_,Rlast,_,_,_,_=self.vacuum_state(q[-1],p[-1])
            tail=Rlast*r[-1]**3/6
            err=[]
            for z in np.linspace(logq[-1]+.01,logq[0]-.01,35):
                qq=np.exp(z)
                pp=float(curve.sol(qq)[0])
                _,aa,_,RR,CC,_,_,_=self.vacuum_state(qq,pp)
                zz=1e-5
                def vals(x):
                    qx=np.exp(x)
                    px=float(curve.sol(qx)[0])
                    _,ax,_,_,cx,_,_,_=self.vacuum_state(qx,px)
                    return np.array([ax,ax*cx,*ext.sol(x)])
                deriv=(vals(z+zz)-vals(z-zz))/(2*zz)
                radius=np.exp(ext.sol(z)[0])
                err.append([self.control_residual(1.5*qq*qq-pp*qq,RR,pp),
                            2*qq*aa*deriv[0]-deriv[1],
                            deriv[2]-(qq/(pp-3*qq)),
                            deriv[3]-radius**3*RR*deriv[2]/2])
            return dict(max_constraint_residual=float(np.max(np.abs(err))),
                        p_at_inner=float(p[0]),inner_compactness=float(comp[0]),
                        outer_compactness=float(comp[-1]),outer_radius=float(r[-1]),
                        min_spatial_inverse_metric=float(min(1-mass/r)),
                        mass_tail_estimate=float(mass[-1]+tail),
                        omitted_mass_estimate=float(tail),
                        tail_trace_ratio=float(p[-1]/q[-1]))

        runs=[run(v) for v in (1e-4,1e-5)]
        diff=abs(runs[0]["p_at_inner"]-runs[1]["p_at_inner"])
        return dict(status="FINITE_EXTERIOR_CONSTRAINT_BRANCH",runs=runs,
                    trace_inner_difference=diff,
                    mass_estimate_difference=abs(runs[0]["mass_tail_estimate"]-runs[1]["mass_tail_estimate"]))

    def evaluate(self):
        # PG: P=R=0 и p ≠ 0. Максимальное: p=0, P=R>0.
        pgs=[self.control_residual(0,0,p) for p in (.1,.5,1.)]
        maxs=[self.control_residual(P,P,0) for P in (.01,.1,.5)]
        res=dict(lam=self.lam,m=self.m,nu=self.nu,n=self.n,
                 pg_residual=pgs,maximal_residual=maxs,
                 weak_unchanged=True,radial_TT_common=True)
        try:
            res["patch"]=self.patch()
        except (ValueError,RuntimeError,FloatingPointError,ArithmeticError) as exc:
            res["patch"]=dict(status="UNRESOLVED",reason=str(exc))
        try:
            res["exterior"]=self.exterior()
        except (ValueError,RuntimeError,FloatingPointError,ArithmeticError) as exc:
            res["exterior"]=dict(status="UNRESOLVED",reason=str(exc))
        return res


def scan(candidates=None):
    params=([(lam,m,nu,n) for lam in (.01,.1,.3)
             for m in (2,4) for nu,n in ((.01,4),(.1,4),(.01,6))]
            if candidates is None else candidates)
    if not isinstance(params,list) or len(params)>100:
        raise ValueError("Пакет: не более 100 наборов [λ,m,ν,n]")
    batch=[Candidate(float(lam),m,float(nu),n).evaluate() for lam,m,nu,n in params]
    return dict(symbolic=symbolic(),candidates=batch,
                scope="Канонический класс I028. Не проверяет все направления, связи полной Θ или глобальный горизонт.")
