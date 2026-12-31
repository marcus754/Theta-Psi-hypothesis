"""I029. Конструктивная сферическая проба нелинейной массовой связи.
Не полное тензорное действие: проверяет совместную вариацию двухмерной
причинной формы, площадного радиуса и фазового нулевого потока.
"""
import math
import numpy as np
import sympy as s
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar


def symbolic():
    v,r,x=s.symbols("v r x",real=True)
    X=s.Function("X")(v,r)
    B=s.Function("B")(v,r)
    V=s.Function("V")(x)
    g=s.Matrix([[-X*B**2,B],[B,0]])
    gi=g.inv()
    coords=[v,r]
    # Независимо от массового тождества: прямая вариация
    # r² R_2 + V(X), X=g^{ab}∂_a r∂_b r.
    gamma=[[[s.simplify(sum(gi[k,l]*(s.diff(g[l,j],coords[i])+
              s.diff(g[l,i],coords[j])-s.diff(g[i,j],coords[l]))/2
              for l in range(2))) for j in range(2)] for i in range(2)]
              for k in range(2)]
    hess=s.Matrix(2,2,lambda i,j:-gamma[1][i][j])
    box=s.trace(gi*hess)
    dr=s.Matrix([0,1])
    E=2*r*(g*box-hess)+2*X*g+(s.diff(V,x).subs(x,X)-2)*dr*dr.T-g*V.subs(x,X)/2
    # Подставить X через m=r f(X), B=-f' и V=4X-2 f/f'.
    f=s.Function("f")(x)
    fp=s.diff(f,x)
    fpp=s.diff(f,x,2)
    md=s.symbols("Mdot",real=True)
    subs={s.diff(X,r):-f/(r*fp),s.diff(X,v):md/(r*fp),
          s.diff(B,r):fpp*f/(r*fp),s.diff(B,v):-fpp*md/(r*fp),
          X:x,B:-fp}
    potential=4*x-2*f/fp
    actual=E.applyfunc(lambda z:s.simplify(z.subs(
        {V.subs(x,X):potential.subs(x,X),
         s.diff(V,x).subs(x,X):s.diff(potential,x).subs(x,X)}).subs(subs,simultaneous=True)))
    # После двух вариаций: фазовая компонента T_vv=Mdot,
    # остальные равны нулю; уравнение радиуса из тождества диффеоморфизма.
    expected=s.Matrix([[md,0],[0,0]])
    ok=all(s.simplify(z)==0 for z in actual-expected)
    # В статической диагональной записи E^r_r=2rX N'/N+X V_X−V/2.
    # Проверим Н=N(X)=√X(-f'), X'=-f/(r f') подстановкой.
    N=-s.sqrt(x)*fp
    vac=s.simplify(2*r*x*s.diff(N,x)/N*(-f/(r*fp))
                   +x*s.diff(potential,x)-potential/2)
    return dict(variation_exact=ok,residual=[str(s.simplify(z)) for z in actual-expected],
                static_lapse_identity=vac==0,
                energy_barrier_requires_unbounded_lapse="f(X)=∫_X^1 N(z)/√z dz; если N≤C, f≤2C")


class Law:
    def __init__(self,epsilon):
        if not 0<epsilon<=1:
            raise ValueError("0<ε≤1")
        self.e=epsilon

    def h(self,x):
        return 2*x-x*x+self.e*(1-x)**2/x

    def mass(self,x):
        # f=∫_x^1 h(z) dz. Стабильнее в слабой области:
        y=1-x
        return y-y**3/3+self.e*(-math.log(x)-y-y*y/2)

    def mass_log(self,u):
        x=math.exp(-u)
        y=-math.expm1(-u)
        return y-y**3/3+self.e*(u-y-y*y/2)

    def inverse(self,ratio):
        if ratio<0:
            raise ValueError("Отрицательная масса не проверена")
        if ratio==0:
            return 1.
        u=brentq(lambda u:self.mass_log(u)-ratio,0.,max(2.,ratio/self.e+2),
                 xtol=1e-13)
        return math.exp(-u)

    def speed(self,ratio):
        # dr/dv=X h/2; устойчивая форма даже при X→0.
        x=self.inverse(ratio)
        return (2*x*x-x**3+self.e*(1-x)**2)/2

    def regular_initial_slice(self,T=-2):
        # v=T+r. Внутри r≤−T M=0; M' имеет компактную опору.
        # На слое T=const induced g_rr=B(2-XB)>0, так как XB≤1.
        radii=np.array([.01,.1,1.,2.,2.1,2.5,2.9,3.,5.,10.,100.])
        def mass(v):
            z=min(1.,max(0.,v))
            return z**3*(10-15*z+6*z*z)
        X=[self.inverse(mass(T+r)/r) for r in radii]
        compact=[1-x for x in X]
        return dict(T=T,flat_radius=-T,initial_mass=1.,
                    min_X=min(X),max_compactness=max(compact),
                    min_induced_rr=min(self.h(x)*(2-x*self.h(x)) for x in X))

    def minimum(self):
        # производная √X h по X обращается в ноль.
        e=self.e
        x=brentq(lambda x:-5*x**3+(6+3*e)*x*x-2*e*x-e,1e-14,1)
        N=math.sqrt(x)*self.h(x)
        ratio=self.mass(x)
        return dict(X=x,r_over_mass=1/ratio,lapse=N,redshift=1/N-1,
                    ingoing_static_speed=2*self.speed(ratio))

    def radiation_control(self):
        # Только для позднего статического вакуума M=1 и пробной
        # тепловой поверхности, которой в действии потока нет.
        point=self.minimum()
        x0=point["X"]
        r0=point["r_over_mass"]
        N0=point["lapse"]
        def potential(x):
            return math.sqrt(x)*self.h(x)*self.mass(x)
        # По внешнему диапазону X∈[X0,1] выбираем максимум N/r
        # с проверкой каждого локального максимума, включая края.
        grid=np.linspace(x0,1,1001)
        vals=[potential(x) for x in grid]
        maxima=[(vals[0],x0),(vals[-1],1.)]
        for i in range(1,len(grid)-1):
            if vals[i]>=vals[i-1] and vals[i]>=vals[i+1]:
                opt=minimize_scalar(lambda x:-potential(x),
                        bounds=(grid[i-1],grid[i+1]),method="bounded",
                        options={"xatol":1e-13})
                maxima.append((-opt.fun,opt.x))
        peak,x=max(maxima)
        fraction=min(1.,(N0/(r0*peak))**2)
        return dict(photon_radius=1/self.mass(x),bcrit=1/peak,
                    lambert_first_escape=fraction,
                    first_pulse_energy_over_rest=(1-N0)*fraction,
                    local_heat_over_rest=1/N0-1,
                    available_heat_at_infinity=1-N0)

    def trace(self):
        # Нулевой пакет Ψ: гладкая M(v) растёт от 0 до 1 при 0<v<1.
        # При v≤0 точно плоская центральная область. v — входящая
        # фазовая координата; наружу луч движется по своей характеристике.
        def M(v):
            z=min(1.,max(0.,v))
            return z**3*(10-15*z+6*z*z)
        # Начать незапертыми лучами. Целевой конечный внешний радиус.
        # Сильная точка r=1.5 для конечной μ=1; внутрь центра не идём.
        out=[]
        for v0,r0 in ((-.5,.8),(0.,1.2),(.5,1.48),(1.,1.5)):
            # Интегрирование r как независимой переменной: положительность
            # скорости доказана, так что замена регулярна. Время v вычисляется,
            # а не назначается. Два допуска.
            def rhs(r,y):
                return [1/self.speed(M(y[0])/r)]
            limit=v0+8*(3-r0)/self.e
            sols=[solve_ivp(rhs,(r0,3.),[v0],rtol=tol,atol=tol/10,
                            max_step=.006,dense_output=True)
                  for tol in (2e-7,2e-9)]
            if not all(sol.success for sol in sols):
                raise ValueError("Не достигнут внешний край")
            sol=sols[-1]
            arrival=float(sol.y[0,-1])
            out.append(dict(v_start=v0,r_start=r0,arrival=arrival,
                            upper_bound=limit,
                            arrival_difference=abs(arrival-sols[0].y[0,-1]),
                            min_sampled_speed=min(1/rhs(r,y)[0]
                            for r,y in zip(sol.t,sol.y.T))))
        return out


def scan():
    # Пакет изменяет не кинематическую траекторию, а один коэффициент закона.
    rows=[]
    for e in (.5,.1,.01,.001,.0001,.00001,.000001):
        law=Law(e)
        row=dict(epsilon=e,**law.minimum(),initial=law.regular_initial_slice())
        # Самые медленные лучи всё равно аналитически имеют нижнюю оценку.
        row["rays"]=law.trace()
        row["radiation_control"]=law.radiation_control()
        rows.append(row)
    return dict(symbolic=symbolic(),candidates=rows,
                scope="Точный сферический фазовый поток; центр до прихода, наружные лучи, не полная Θ и не продолжение через r=0.")
