"""Конечные объёмы для гамильтоновой эволюции скалярного кандидата.

Коэффициенты берутся из символического действия. Центр и внешняя граница
не пропускают поток. Время — часы невозмущённой удалённой опорной области.
"""
import argparse
import json
from functools import lru_cache

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from скалярное_действие_общего_распространения import action_data


@lru_cache(maxsize=1)
def coefficients():
    e=action_data()
    values=[e[name] for name in ('n','Ct','Cs','Cm')]
    return sp.lambdify(e['q'],values+[sp.diff(v,e['q']) for v in values],'numpy')


class RadialAction:
    def __init__(self,cells=128,outer=16.,mu=1.,kappa=1.,c=1.):
        if cells<16 or min(outer,mu,kappa,c)<=0:
            raise ValueError('Нужны положительные параметры и не менее 16 ячеек')
        self.cells,self.outer,self.mu,self.kappa,self.c=cells,outer,mu,kappa,c
        self.dr=outer/cells
        edges=np.linspace(0,outer,cells+1)
        self.r=(edges[1:]+edges[:-1])/2
        self.volume=4*np.pi*np.diff(edges**3)/3
        self.area=4*np.pi*edges[1:-1]**2

    def divergence(self,flux):
        weighted=np.concatenate(([0.],self.area*flux,[0.]))
        return np.diff(weighted)/self.volume

    def rhs(self,t,flat):
        q,p,z,Pq,Pp,Pz=flat.reshape(6,self.cells)
        n,Ct,Cs,Cm,dn,dCt,dCs,dCm=coefficients()(q)
        gq,gp,gz=np.diff(np.array([q,p,z]),axis=1)/self.dr
        faceCs=(Cs[1:]+Cs[:-1])/2
        qdot=self.c**2*Pq/(self.kappa*n**2)
        pdot,zdot=Pp/Ct,Pz/Ct
        # Вариация средней Cs на грани по каждой из двух соседних q.
        face_energy=self.c**2*self.area*self.dr*(gp**2+gz**2)/2
        adjacent=np.zeros(self.cells)
        adjacent[:-1]+=face_energy/2
        adjacent[1:]+=face_energy/2
        Pqdot=(self.kappa*self.divergence(gq)
               +self.c**2*Pq**2*dn/(self.kappa*n**3)
               +(Pp**2+Pz**2)*dCt/(2*Ct**2)
               -self.mu**2*dCm*(p**2+z**2)/2-dCs*adjacent/self.volume)
        Ppdot=self.c**2*self.divergence(faceCs*gp)-self.mu**2*Cm*p
        Pzdot=self.c**2*self.divergence(faceCs*gz)-self.mu**2*Cm*z
        return np.array([qdot,pdot,zdot,Pqdot,Ppdot,Pzdot]).ravel()

    def observe(self,flat):
        q,p,z,Pq,Pp,Pz=flat.reshape(6,self.cells)
        n,Ct,Cs,Cm,*_=coefficients()(q)
        gq,gp,gz=np.diff(np.array([q,p,z]),axis=1)/self.dr
        faceCs=(Cs[1:]+Cs[:-1])/2
        kinetic=self.c**2*Pq**2/(2*self.kappa*n**2)+(Pp**2+Pz**2)/(2*Ct)
        potential=self.mu**2*Cm*(p**2+z**2)/2
        gradients=self.area*self.dr*(self.kappa*gq**2+self.c**2*faceCs*(gp**2+gz**2))/2
        charge=p*Pz-z*Pp
        norm=np.sum(self.volume*np.abs(charge))
        s=(1-q)/(1+q)
        return dict(energy=float(np.sum(self.volume*(kinetic+potential))+np.sum(gradients)),
                    charge=float(np.sum(self.volume*charge)),s_min=float(s.min()),
                    q_min=float(q.min()),q_max=float(q.max()),
                    charge_radius=float(np.sum(self.volume*self.r*np.abs(charge))/norm)
                    if norm else 0.,outgoing_min=float(np.min(self.c/n)),
                    outer_q=float(q[-1]))

    def local_charge_residual(self,flat):
        q,p,z,Pq,Pp,Pz=flat.reshape(6,self.cells)
        rhs=self.rhs(0,flat).reshape(6,self.cells)
        _,_,Cs,*_=coefficients()(q)
        faceCs=(Cs[1:]+Cs[:-1])/2
        gp,gz=np.diff(np.array([p,z]),axis=1)/self.dr
        flux=-self.c**2*faceCs*((p[1:]+p[:-1])*gz-(z[1:]+z[:-1])*gp)/2
        derivative=rhs[1]*Pz+p*rhs[5]-rhs[2]*Pp-z*rhs[4]
        return derivative+self.divergence(flux)

    def initial(self,amplitude=.05,center=4.,width=.7,wave_number=2.):
        y=np.zeros((6,self.cells))
        envelope=amplitude*np.exp(-((self.r-center)/width)**2/2)
        y[1]=envelope*np.cos(wave_number*self.r)
        y[2]=-envelope*np.sin(wave_number*self.r)
        omega=np.sqrt(self.mu**2+self.c**2*wave_number**2)
        # Отрицательный радиальный волновой вектор и положительная частота.
        y[4]=omega*y[2]
        y[5]=-omega*y[1]
        return y.ravel()


def evolve(cells=128,end=6.,amplitude=.05,outer=16.,rtol=2e-8,
           q_limit=.995):
    if end<=0 or amplitude<=0 or rtol<=0 or not .9<q_limit<1:
        raise ValueError('Нужны положительные параметры и 0.9<q_limit<1')
    model=RadialAction(cells,outer)
    initial=model.initial(amplitude)
    def threshold(t,y):
        return q_limit-np.max(y.reshape(6,cells)[0])
    threshold.terminal=True
    threshold.direction=-1
    def lower_threshold(t,y):
        return np.min(y.reshape(6,cells)[0])+q_limit
    lower_threshold.terminal=True
    lower_threshold.direction=-1
    solution=solve_ivp(model.rhs,(0,end),initial,method='DOP853',rtol=rtol,
                       atol=rtol/100,max_step=model.dr/3,events=(threshold,lower_threshold),
                       dense_output=True)
    if not solution.success:
        raise RuntimeError(solution.message)
    times=np.linspace(0,solution.t[-1],121)
    states=solution.sol(times).T
    history=[model.observe(y) for y in states]
    start=history[0]
    return dict(cells=cells,outer=outer,amplitude=amplitude,q_limit=q_limit,
                end=float(times[-1]),
                threshold_reached=bool(len(solution.t_events[0])),initial=start,final=history[-1],
                lower_threshold_reached=bool(len(solution.t_events[1])),
                min_q=min(row['q_min'] for row in history),
                min_s=min(row['s_min'] for row in history),
                min_s_time=float(times[np.argmin([row['s_min'] for row in history])]),
                min_charge_radius=min(row['charge_radius'] for row in history),
                energy_error=max(abs(row['energy']/start['energy']-1) for row in history),
                charge_error=max(abs(row['charge']/start['charge']-1) for row in history),
                local_charge_residual=max(float(np.max(np.abs(model.local_charge_residual(y))))
                                          for y in states),
                outer_q_max=max(abs(row['outer_q']) for row in history))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cells',type=int,default=128)
    parser.add_argument('--end',type=float,default=6.)
    parser.add_argument('--amplitude',type=float,default=.05)
    parser.add_argument('--outer',type=float,default=16.)
    parser.add_argument('--q-limit',type=float,default=.995)
    args=parser.parse_args()
    print(json.dumps(evolve(**vars(args)),ensure_ascii=False,indent=2))
