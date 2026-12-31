"""Конечновременная радиальная эволюция из глобальных начальных данных
I027. Полные уравнения указанного разделимого P(K,A), без заданной метрики.
Внешний край численный; доказательство продолжения до бесконечности
при t>0 не производится. Вырожденные/несходящиеся прогоны не считаются
физическими решениями.
"""
import math
import numpy as np
from scipy.integrate import cumulative_trapezoid
from глобальные_связи import Law,Initial


def diff(x,dx,parity=1):
    # Центральная производная и регулярность на оси r=0.
    out=np.empty_like(x)
    padded=np.concatenate([parity*x[...,1::-1],x],axis=-1)
    out[...,:-2]=(padded[...,:-4]-8*padded[...,1:-3]+8*padded[...,3:-1]-padded[...,4:])/(12*dx)
    out[...,-2]=(x[...,-1]-x[...,-3])/(2*dx)
    out[...,-1]=(3*x[...,-1]-4*x[...,-2]+x[...,-3])/(2*dx)
    return out


def radial_divergence(q,N,L,dr):
    n=len(N);faces=np.arange(n+1)*dr
    flux=np.zeros((q.shape[0],n+1))
    coeff=N/L
    flux[:,1:-1]=faces[1:-1]**2*(coeff[1:]+coeff[:-1])/2*(q[:,1:]-q[:,:-1])/dr
    flux[:,-1]=faces[-1]**2*coeff[-1]*(q[:,-1]-q[:,-2])/dr
    volume=(faces[1:]**3-faces[:-1]**3)/3
    return (flux[:,1:]-flux[:,:-1])/(volume*L)



class Evolution:
    def __init__(self,law,cells=192,outer=2.,scale=1.):
        self.law,self.cells,self.outer=law,cells,outer
        self.dr=outer/cells
        self.r=(np.arange(cells)+.5)*self.dr
        ini=Initial(law,scale)
        fields=[ini.at(r) for r in self.r]
        self.y0=np.array([[f["mu"] for f in fields],[f["D"] for f in fields],
                          *np.array([f["q"] for f in fields]).T,
                          *np.array([f["Pi"] for f in fields]).T])
        self.A0=np.array([f["A"] for f in fields])
        self.H0=self.r**2*law.ga(self.A0)
        aux0=self.aux_no_lapse(self.y0)
        self.L0=aux0[0]
        self.B0=aux0[-1]
        self.mass0=ini.mu+ini.W**2

    def aux_no_lapse(self,y):
        mu,D,q,Pi=y[0],y[1],y[2:4],y[4:6]
        r,dr,F=self.r,self.dr,self.law.F
        inv=1-mu/r
        if np.min(inv)<=0 or not np.all(np.isfinite(y)):
            raise ValueError("Площадная карта недопустима")
        L=1/np.sqrt(inv)
        qp=diff(q,dr)
        J=np.sum(Pi*qp,axis=0)
        Dp=diff(D,dr)
        Q=r*(J-Dp)/(4*F)
        K=self.law.invert_K(D-4*F*Q/3)
        kt=(K-Q)/3
        rho=(np.sum(Pi**2+inv*qp**2+self.law.mass**2*q**2,axis=0))/2
        kin=F*(-4*K*kt+6*kt**2)
        # H' = B + r² L (g-A g_A), H=r²g_A.
        B=L*(2*F*diff(mu,dr,-1)-r*r*(rho+kin-self.law.f(K)+K*self.law.fk(K)))
        return L,qp,J,Dp,K,kt,rho,kin,B

    def lapse(self,L,B):
        r,dr,law=self.r,self.dr,self.law
        # Сбалансированная квадратура: интегрируем отклонение от точного
        # исходного профиля; вычитается лишь погрешность дискретизации.
        # Независимая невязка исходной (не вычтенной) связи измеряется ниже.
        # H' нелинейна по H: последовательное midpoint-решение.
        dB=B-self.B0
        H=np.empty_like(r)
        Hprev=dB[0]*r[0]/3
        def source(x,Lx,L0x,h0,A0,delta,dBx):
            aa=law.invert_A((h0+delta)/(x*x))
            return dBx+x*x*(Lx*(law.g(aa)-aa*law.ga(aa))-L0x*(law.g(A0)-A0*law.ga(A0)))
        H[0]=self.H0[0]+Hprev
        for j in range(1,len(r)):
            j0=j-1
            d0=source(r[j0],L[j0],self.L0[j0],self.H0[j0],self.A0[j0],Hprev,dB[j0])
            hm=Hprev+dr*d0/2
            xm=(r[j0]+r[j])/2; lm=(L[j0]+L[j])/2
            a0=(self.A0[j0]+self.A0[j])/2
            h0=xm*xm*law.ga(a0)
            dm=source(xm,lm,(self.L0[j0]+self.L0[j])/2,h0,a0,hm,(dB[j0]+dB[j])/2)
            Hprev+=dr*dm
            H[j]=self.H0[j]+Hprev
        A=np.array([law.invert_A(h/(x*x)) for h,x in zip(H,r)])
        integral=cumulative_trapezoid(L*A,r,initial=0.)
        logN=integral-integral[-1]
        if np.max(np.abs(logN))>20:
            raise ValueError("Ход вышел за допустимый численный диапазон")
        return np.exp(logN),A,H

    def fields(self,y):
        L,qp,J,Dp,K,kt,rho,kin,B=self.aux_no_lapse(y)
        N,A,H=self.lapse(L,B)
        return L,qp,J,Dp,K,kt,rho,kin,B,N,A,H

    def rhs(self,y):
        r,dr,law=self.r,self.dr,self.law
        mu,D,q,Pi=y[0],y[1],y[2:4],y[4:6]
        L,qp,J,Dp,K,kt,rho,kin,B,N,A,H=self.fields(y)
        inv=1-mu/r
        beta=-N*r*kt
        lambdap=(diff(mu,dr,-1)/r-mu/r**2)/(2*inv)
        fk=law.fk(K)
        # Канонические уравнения из вариации всей радиальной плотности.
        lambdat=N*r*((J-diff(fk,dr))/(4*law.F)-kt*(L*A+lambdap))
        mut=2*r*inv*lambdat
        U=law.mass**2*np.sum(q*q,axis=0)/2
        material=np.sum(Pi**2+inv*qp**2,axis=0)/2-U
        Dt=N*(2*law.F*mu/r**3-4*law.F*A/(r*L)-2*law.F*kt**2+
              law.f(K)+law.g(A)-A*law.ga(A)-fk*(K-2*kt)+material)+beta*(Dp+2*D/r)
        qt=N*Pi+beta*qp
        Pit=radial_divergence(q,N,L,dr)-N*law.mass**2*q+beta*diff(Pi,dr)-N*K*Pi
        return np.vstack([mut,Dt,qt,Pit])

    def measure(self,y):
        r,dr,law=self.r,self.dr,self.law
        L,qp,J,Dp,K,kt,rho,kin,B,N,A,H=self.fields(y)
        hc=diff(H,dr,-1)-(B+r*r*L*(law.g(A)-A*law.ga(A)))
        mc=Dp+4*law.F*(K-3*kt)/r-J
        # Невязки вдали от центра, где явный 1/r; отдельно центр конечен.
        amplitude=np.max(np.abs(B))
        # Собственная энергия на слое; не объявляется сохраняемой.
        energy=np.maximum(rho,0)*r*r*L
        rr=float(np.interp(.5*np.sum(energy),np.r_[0.,np.cumsum(energy)],np.r_[0.,r+dr/2]))
        speeds,valid=law.characteristics(K,A)
        matter=(rho>1e-5*np.max(rho))&(J>0)&(K<0)&valid
        maxv=float(np.max(speeds[matter])) if np.any(matter) else None
        # Ассимптотический контроль H: ненулевой предел в чистой
        # степени q>=4 несовместим с конечной нормировкой N на бесконечности.
        mu=y[0];W=r[-1]**3*kt[-1]
        kk=np.interp(.55,r,K);aa=np.interp(.55,r,A)
        probe,valid55=law.characteristics(np.array(kk),np.array(aa))
        return dict(max_compactness=float(np.max(mu/r)),
            causal_compactness=float(np.max(mu/r+(r*kt)**2)),
            min_outgoing_expansion_factor=float(np.min(1/L+r*kt)),
            speed_at_r055=float(probe) if valid55 else None,
            min_lapse=float(np.min(N)),
            half_energy_radius=rr,mass_tail_estimate=float(mu[-1]+W**2/r[-1]**3),
            hamiltonian_residual=float(np.max(np.abs(hc[2:-2]))/(1+amplitude)),
            momentum_residual=float(np.max(np.abs(mc[2:-2]))),
            outer_flux_H=float(H[-1]),max_speed_inward=maxv,
            degenerate_points=int(np.count_nonzero(~valid)))

    def run(self,end=.002,max_steps=2000):
        y=self.y0.copy();t=0.;steps=0
        start=self.measure(y)
        # Для явного метода используем ограниченный шаг и проверку
        # сходимости. Отдельно контролируем отсутствие сверхсветовой
        # характеристики в физике, а не искусственно ограничиваем скорость.
        dt=min(end/20,self.dr/500)
        try:
            while t<end-1e-15:
                h=min(dt,end-t)
                k1=self.rhs(y); k2=self.rhs(y+h*k1/2)
                k3=self.rhs(y+h*k2/2); k4=self.rhs(y+h*k3)
                y+=h*(k1+2*k2+2*k3+k4)/6
                t+=h;steps+=1
                if steps>=max_steps and t<end-1e-15:
                    raise ValueError("Лимит шагов")
            last=self.measure(y)
            return dict(status="FINITE_INTERVAL",time=t,steps=steps,initial=start,final=last,
                        state=y,grid=self.r)
        except (ValueError,ArithmeticError,FloatingPointError) as exc:
            return dict(status="UNRESOLVED",time=t,steps=steps,initial=start,reason=str(exc))


def comparison(law,end=.002,cells=(96,192,384),scale=1.):
    runs=[Evolution(law,n,scale=scale).run(end) for n in cells]
    errors=[]
    if all(x["status"]=="FINITE_INTERVAL" for x in runs):
        for coarse,fine in zip(runs,runs[1:]):
            ref=np.asarray([np.interp(coarse["grid"],fine["grid"],row) for row in fine["state"]])
            error=np.abs(ref-coarse["state"])
            interior=(coarse["grid"]>=.1)&(coarse["grid"]<=.9)
            errors.append(dict(all=float(np.max(error)),
                               interior=float(np.max(error[:,interior])),
                               per_field=list(map(float,np.max(error,axis=1)))))
        finite=all(x["final"]["hamiltonian_residual"]<2e-3 and
                   abs(x["final"]["mass_tail_estimate"]-x["initial"]["mass_tail_estimate"])<2e-4
                   for x in runs)
        regional=finite and len(errors)>=2 and errors[-1]["interior"]<.8*errors[-2]["interior"]
        full=regional and errors[-1]["all"]<.8*errors[-2]["all"]
    else: regional=full=False
    for x in runs:
        x.pop("state",None);x.pop("grid",None)
    return dict(status="CONVERGED_FINITE_DOMAIN" if full else
                "REGIONAL_CONVERGENCE_CENTER_UNRESOLVED" if regional else "UNRESOLVED",
                scale=scale,grid_pair=list(cells),errors=errors,runs=runs,
                global_reachability="NOT_PROVEN")


def collapse_check(expr):
    """Полная начальная связь для любого P из I025; эволюция лишь там,
    где выведено обращение кинетики и уравнения использованного класса."""
    from глобальные_связи import GeneralLaw,evolution_law
    try: gl=GeneralLaw(expr)
    except ValueError as exc:
        return dict(status="UNRESOLVED",reason=str(exc))
    rows=[]
    law=evolution_law(expr)
    scales=(1.,12.,24.) if law is not None and law.p==law.q==4 else (1.,12.)
    for scale in scales:
        try:
            ans=Initial(gl,scale).check()
            low=Initial(gl,scale,tol=1e-10).check()
            ans["mass_refinement_difference"]=abs(ans["mass_radius"]-low["mass_radius"])
            ans["scale"]=scale
        except (ArithmeticError,ValueError) as exc:
            ans=dict(status="UNRESOLVED",reason=str(exc),scale=scale)
        rows.append(ans)
    dynamic=[]
    if law is None:
        dynamic=[dict(status="UNSUPPORTED_OPERATOR",reason="Нелинейное обращение смешанных связей ещё не выведено")]
    else:
        for row in rows:
            if row["status"]!="GLOBAL_INITIAL_DATA" or not row["initial_untrapped"]:
                continue
            if row["fastest_inward_matter_region"]["speed"]>100:
                dynamic.append(dict(status="UNRESOLVED_CFL",scale=row["scale"],
                                    reason="Слишком жёсткий главный символ для проверенного явного метода"))
                continue
            dynamic.append(comparison(law,scale=row["scale"]))
    return dict(status="INITIAL_CONSTRAINTS_CHECKED",initial=rows,evolution=dynamic,
                global_reachability="NOT_PROVEN")
