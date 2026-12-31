"""I027. Гладкие одно-конечные начальные данные полного сферического
сектора F R + f(K)+g(A)+ минимальное комплексное Ψ. Вне носителя
K,A,Ψ нулевые, но учитывается точный хвост пространственной деформации.
Решаются обе связи, в том числе собственная энергия Θ.
"""
from dataclasses import dataclass
import math
import numpy as np
import sympy as s
from вакуумный_отклик import K as KS,A as AS,principal
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


@dataclass(frozen=True)
class Law:
    # f=-b K^p; g=d A^q + alpha A²/2.
    # alpha=0 — именно нелинейная поправка I025 без слабого члена.
    p: int=4
    q: int=4
    b: float=1.
    d: float=1.
    alpha: float=0.
    F: float=1.
    mass: float=.2

    def __post_init__(self):
        if self.p<4 or self.q<4 or self.p%2 or self.q%2:
            raise ValueError("Поддержаны чётные степени >=4")
        if min(self.b,self.d,self.F)<=0 or self.alpha<0:
            raise ValueError("Некорректные коэффициенты")

    def f(self,K): return -self.b*K**self.p
    def fk(self,K): return -self.b*self.p*K**(self.p-1)
    def fkk(self,K): return -self.b*self.p*(self.p-1)*K**(self.p-2)
    def g(self,A): return self.d*A**self.q+self.alpha*A*A/2
    def ga(self,A): return self.d*self.q*A**(self.q-1)+self.alpha*A
    def gaa(self,A): return self.d*self.q*(self.q-1)*A**(self.q-2)+self.alpha

    def P(self,K,A): return self.f(K)+self.g(A)
    def pk(self,K,A): return self.fk(K)
    def pa(self,K,A): return self.ga(A)
    def pkk(self,K,A): return self.fkk(K)
    def pka(self,K,A): return 0.
    def paa(self,K,A): return self.gaa(A)

    def characteristics(self,K,A):
        b,d=self.fkk(K),self.gaa(A)
        # Точный I025, для диагональной матрицы H.
        with np.errstate(divide="ignore",invalid="ignore"):
            C=6*self.F-8*self.F**2/b
            G=2*self.F-8*self.F**2/d
            v=np.sqrt(-G/C)
        valid=np.isfinite(C)&np.isfinite(G)&(C>0)&(G<0)
        return np.where(valid,v,np.nan),valid

    def invert_K(self,target):
        # f_K -4F K/3 = target (строго убывает).
        x=-target/(4*self.F/3)
        for _ in range(30):
            dx=(self.fk(x)-4*self.F*x/3-target)/(self.fkk(x)-4*self.F/3)
            x=x-dx
            if np.max(np.abs(dx))<1e-12:
                return x
        raise ValueError("Не сошлось обращение кинетики")

    def invert_A(self,h):
        # g_A = h. Точный обратный закон для чистой степени.
        if self.alpha==0:
            return np.sign(h)*(np.abs(h)/(self.d*self.q))**(1/(self.q-1))
        return brentq(lambda a:self.ga(a)-h,-max(1,abs(h)/self.alpha),
                      max(1,abs(h)/self.alpha),xtol=1e-13)


class GeneralLaw:
    """Все гладкие вакуумные P(K,A) I025, для решения начальных связей."""
    F=1.
    mass=.2
    def __init__(self,p):
        if any(s.cancel(x.subs({KS:0,AS:0}))!=0 for x in (p,s.diff(p,KS),s.diff(p,AS))):
            raise ValueError("Вакуум P и первые вариации должны исчезать")
        self.P=s.lambdify((KS,AS),p,"numpy")
        self.pk=s.lambdify((KS,AS),s.diff(p,KS),"numpy")
        self.pa=s.lambdify((KS,AS),s.diff(p,AS),"numpy")
        self.pkk=s.lambdify((KS,AS),s.diff(p,KS,2),"numpy")
        self.pka=s.lambdify((KS,AS),s.diff(p,KS,AS),"numpy")
        self.paa=s.lambdify((KS,AS),s.diff(p,AS,2),"numpy")
        _,det,coef=principal(p,s.Integer(1))
        self.coef=None if coef is None else s.lambdify((KS,AS),coef,"numpy")
    def characteristics(self,k,a):
        if self.coef is None:
            return np.nan,False
        with np.errstate(all="ignore"):
            try:
                C,D,G=map(float,self.coef(float(k),float(a)))
                disc=D*D-C*G
                if not (np.isfinite(C) and np.isfinite(D) and np.isfinite(G)
                        and C>0 and G<0 and disc>=0):
                    return np.nan,False
                return max(abs(D+math.sqrt(disc)),abs(D-math.sqrt(disc)))/C,True
            except (ZeroDivisionError,ValueError):
                return np.nan,False

def evolution_law(expr):
    """Только точный поддержанный разделимый вид. Не заменять смешанный
    кандидат похожей моделью."""
    from sympy import Poly
    if not expr.is_polynomial(KS,AS):
        return None
    terms=Poly(expr,KS,AS).terms()
    ks=[(i,c) for (i,j),c in terms if i>=4 and i%2==0 and j==0 and c<0]
    aa=[(j,c) for (i,j),c in terms if j>=4 and j%2==0 and i==0 and c>0]
    if len(terms)==2 and len(ks)==len(aa)==1:
        return Law(p=ks[0][0],q=aa[0][0],b=float(-ks[0][1]),d=float(aa[0][1]))
    return None


def profiles(r,scale=1.,compact=True):
    """Регулярный центр, входящий пакет Ψ. Значение и производные.
    S гладкая до третьего порядка на границе, достаточно для действия.
    """
    if compact:
        t=max(1-r*r,0.)
        S=t**4
        Sp=-8*r*t**3
        T=r*r*S
        Tp=2*r*S+r*r*Sp
        Z=r*S
        Zp=S+r*Sp
    else:
        S=math.exp(-r*r)
        Sp=-2*r*S
        T=r*r*S
        Tp=2*r*S+r*r*Sp
        Z=r/(1+r*r)**1.5
        Zp=(1-2*r*r)/(1+r*r)**2.5
    K=-.16*scale*T
    Kp=-.16*scale*Tp
    A=.04*scale*Z
    Ap=.04*scale*Zp
    q=np.array([.25*scale*S,0.])
    qp=np.array([.25*scale*Sp,0.])
    Pi=np.array([-.10*scale*S,.04*scale*S])
    return K,Kp,A,Ap,q,qp,Pi


class Initial:
    def __init__(self,law,scale=1.,outer=1.,compact=True,tol=1e-12):
        self.law,self.scale,self.outer,self.compact=law,scale,outer,compact
        if compact and outer!=1:
            raise ValueError("Точная внешняя область начинается при r=1")
        F=law.F
        def rhs(r,y):
            W,mu,logN=y
            if r<=1e-12:
                return [0.,0.,0.]
            K,Kp,A,Ap,q,qp,Pi=profiles(r,scale,compact)
            kt=W/r**3
            inv=1-mu/r
            if inv<=0:
                raise ValueError("Начальная площадная карта вырождена")
            L=1/math.sqrt(inv)
            J=float(Pi@qp)
            rho=(Pi@Pi+inv*(qp@qp)+law.mass**2*(q@q))/2
            kin=F*(-4*K*kt+6*kt*kt)
            P=law.P(K,A)
            pp=law.pk(K,A)*K+law.pa(K,A)*A
            hprime=2*r*law.pa(K,A)+r*r*(law.paa(K,A)*Ap+law.pka(K,A)*Kp)
            return [r*r*K+r**3*(law.pkk(K,A)*Kp+law.pka(K,A)*Ap-J)/(4*F),
                    (r*r*(rho+kin-P+pp)+hprime/L)/(2*F),
                    L*A]
        self.rhs=rhs
        self.sol=solve_ivp(rhs,(0.,outer),[0.,0.,0.],rtol=tol,atol=tol*.01,
                           dense_output=True,max_step=outer/500)
        if not self.sol.success:
            raise ValueError(self.sol.message)
        self.W,self.mu,self.logN=self.sol.y[:,-1]

    def at(self,r):
        law=self.law
        K,Kp,A,Ap,q,qp,Pi=profiles(r,self.scale,self.compact)
        if r<=self.outer:
            W,mu,logN=self.sol.sol(r)
            N=math.exp(logN-self.logN)
        elif self.compact:
            W=self.W
            mu=self.mu+self.W**2*(1-1/r**3)
            N=1.
        else:
            raise ValueError("Внешний хвост не решён")
        L=1/math.sqrt(1-mu/r)
        kt=W/r**3
        D=-4*law.F*kt+law.pk(K,A)
        return dict(K=K,A=A,kt=kt,mu=mu,L=L,N=N,D=D,q=q,qp=qp,Pi=Pi)

    def check(self):
        if not self.compact:
            raise ValueError("Глобальная оценка только для точного хвоста")
        # ADM-заряд μ∞ из R3=2μ'/r²; вне носителя точное μ'=3W²/r⁴.
        mass_radius=float(self.mu+self.W**2)
        rs=np.linspace(.025,.975,77)
        mr=0.;hr=0.
        records=[]
        for r in rs:
            y=self.at(r);h=1e-5
            yp,ym=self.at(r+h),self.at(r-h)
            F=self.law.F
            J=y["Pi"]@y["qp"]
            rho=(y["Pi"]@y["Pi"]+y["qp"]@y["qp"]/y["L"]**2+
                 self.law.mass**2*(y["q"]@y["q"]))/2
            K,A,kt=y["K"],y["A"],y["kt"]
            Dprime=(yp["D"]-ym["D"])/(2*h)
            mr=max(mr,abs(Dprime+4*F*(K-3*kt)/r-J))
            Hprime=((r+h)**2*self.law.pa(yp["K"],yp["A"])-(r-h)**2*self.law.pa(ym["K"],ym["A"]))/(2*h)
            rhs=rho+F*(-4*K*kt+6*kt**2)-self.law.P(K,A)+K*self.law.pk(K,A)+A*self.law.pa(K,A)+Hprime/(r*r*y["L"])
            hr=max(hr,abs(2*F*(yp["mu"]-ym["mu"])/(2*h*r*r)-rhs))
            vv,valid=self.law.characteristics(np.array(K),np.array(A))
            if valid and J>0 and K<0:
                records.append((float(vv),float(r),float(J)))
        strongest=max(records,default=(0.,0.,0.))
        # μ/r<1 everywhere on computed interior and analytical exterior.
        dense=np.linspace(.0001,1.,4001)
        comp=np.max(self.sol.sol(dense)[1]/dense)
        comp=max(comp,mass_radius)
        # Compactness associated with both null expansions:
        # g^{-1}(dr,dr)=1-mu/r-(r kt)^2.
        W_dense,mu_dense,_=self.sol.sol(dense)
        causal_comp=float(np.max(mu_dense/dense+(W_dense/dense**2)**2))
        # In the exterior the kt tail exactly cancels the mass-radius
        # correction: causal compactness=mu_inf/r.
        causal_comp=max(causal_comp,mass_radius)
        minN=math.exp(-self.logN)
        yy=self.at(.55)
        speed55,valid55=self.law.characteristics(np.array(yy["K"]),np.array(yy["A"]))
        return dict(status="GLOBAL_INITIAL_DATA" if comp<1 and minN>0 and max(mr,hr)<1e-6 else "UNRESOLVED",
                    mass_radius=mass_radius,max_compactness=float(comp),
                    causal_compactness=causal_comp,initial_untrapped=bool(causal_comp<1),
                    speed_at_r055=float(speed55) if valid55 else None,
                    inward_flux_at_r055=float(yy["Pi"]@yy["qp"]),
                    min_lapse=float(minN),momentum_residual=float(mr),hamiltonian_residual=float(hr),
                    fastest_inward_matter_region=dict(speed=strongest[0],r=strongest[1],inward_flux=strongest[2]),
                    exact_exterior=True,center_regular=True,
                    full_time_evolution="NOT_TESTED",
                    rank_degenerate_vacuum=bool(abs(self.law.pkk(0.,0.)*self.law.paa(0.,0.)-self.law.pka(0.,0.)**2)<1e-15))
