"""Регулярные начальные данные комплексного Ψ с заданным внешним вакуумом.

Никакие уравнения ОТО не подставляются. Решаются обе связи существующего
сферического действия; коэффициенты соответствуют ветви единого конуса.
Граница источника лежит внутри проверяемой вакуумной причинной границы.
"""

import numpy as np
from scipy.integrate import quad, solve_ivp, simpson
from scipy.interpolate import CubicSpline
from .вакуум_с_переносом_тетта import coefficients, vacuum_operator


def smooth_step(r,left=.9,right=.93):
    x=(np.asarray(r)-left)/(right-left)
    value=np.zeros_like(x); derivative=np.zeros_like(x)
    value[x>=1]=1
    mask=(x>0)&(x<1); t=x[mask]
    aa=np.exp(-1/t); bb=np.exp(-1/(1-t)); y=aa/(aa+bb)
    value[mask]=y
    derivative[mask]=y*(1-y)*(1/t**2+1/(1-t)**2)/(right-left)
    return value,derivative


def compact_profile(r,radius=.95):
    r=np.asarray(r); b=np.zeros_like(r); bp=b.copy(); bpp=b.copy()
    mask=(r<radius)&(r>=0)
    rr=r[mask]; d=radius*radius-rr*rr
    value=np.exp(-rr*rr/d)
    dlog=-2*rr*radius**2/d**2
    ddlog=-2*radius**2/d**2-8*rr*rr*radius**2/d**3
    b[mask]=value; bp[mask]=value*dlog; bpp[mask]=value*(dlog*dlog+ddlog)
    return b,bp,bpp


def shell_profile(r,radius=.95,left=.88):
    r=np.asarray(r); b=np.zeros_like(r); bp=b.copy(); bpp=b.copy()
    mask=(r>left)&(r<radius); width=radius-left
    t=(r[mask]-left)/width
    value=np.exp(4-1/t-1/(1-t))
    dlog=(1/t**2-1/(1-t)**2)/width
    ddlog=(-2/t**3-2/(1-t)**3)/width**2
    b[mask]=value; bp[mask]=value*dlog; bpp[mask]=value*(dlog*dlog+ddlog)
    return b,bp,bpp


def vacuum_fields(solution,r):
    r=np.atleast_1d(np.asarray(r,float)); q=solution; eps=q['eps']
    values=np.empty((4,r.size)); inside=r<1
    if np.any(inside):
        values[:,inside]=q['inside'].sol(r[inside])
    if np.any(~inside):
        values[:,~inside]=q['outside'].sol(r[~inside])
    length=np.empty(r.size); dl=length.copy(); ap=length.copy(); jp=length.copy()
    for i,rad in enumerate(r):
        nu,a,v,j=values[:,i]
        c=coefficients(rad,a,v,j,eps).astype(float)
        derivative=np.linalg.solve(c[:4].reshape(2,2),c[4:6])
        length[i]=np.sqrt(c[6]); ap[i],jp[i]=derivative
        dl[i]=vacuum_operator()['slope'](rad,a,v,j,eps,*derivative)
    nu,a,v,j=values
    tau=-(a*v+j+2*v/r)/length
    dtau=-(ap*v+a*j+jp+2*j/r-2*v/r**2)/length-tau*dl
    return dict(nu=nu-q['nuinf'],a=a,da=ap,v=v,j=j,L=length,
                dl=dl,tau=tau,dtau=dtau,k2=-v/(length*r))


def build_source(vacuum,xi=.1,amplitude=.01,radius=.95,inner=1e-5,profile='shell'):
    eps=vacuum['eps']; factor=1-2*eps; qeps=-eps/(2*factor)
    target=vacuum_fields(vacuum,[radius])
    shape=shell_profile if profile=='shell' else compact_profile
    def ingredients(r):
        r=np.atleast_1d(r); b,bp,bpp=shape(r,radius)
        z=amplitude*b; zp=amplitude*bp; zpp=amplitude*bpp
        F=1+xi*z*z/2; Fr=xi*z*zp; Frr=xi*(zp*zp+z*zpp)
        chi,dchi=smooth_step(r)
        vv={key:np.zeros_like(r) for key in ('a','da','tau','dtau')}
        mask=chi>0
        if np.any(mask):
            selected=vacuum_fields(vacuum,r[mask])
            for key in vv:
                vv[key][mask]=selected[key]
        return dict(b=b,z=z,zp=zp,zpp=zpp,F=F,Fr=Fr,Frr=Frr,
                    chi=chi,dchi=dchi,vac=vv,
                    a=chi*vv['a'],da=dchi*vv['a']+chi*vv['da'])
    def weight(rad):
        data=ingredients([rad]); F=data['F'][0]; Fr=data['Fr'][0]
        return (1-3*qeps)*rad*rad*F+(.5-qeps)*rad**3*Fr
    def core_integrand(rad):
        return weight(rad)*(1-float(smooth_step(rad)[0]))
    def exterior_integrand(rad):
        data=ingredients([rad])
        return weight(rad)*float(data['chi'][0]*data['vac']['tau'][0])
    core=quad(core_integrand,0,radius,points=[.9,.93],epsabs=2e-12)[0]
    exterior=quad(exterior_integrand,0,radius,points=[.9,.93],epsabs=2e-12)[0]
    trace=(radius**3*(target['k2'][0]-qeps*target['tau'][0])-exterior)/core
    center_b,_,center_bpp=shape(np.array([0.]),radius)
    center_z=amplitude*center_b[0]; center_zpp=amplitude*center_bpp[0]
    F0=1+xi*center_z*center_z/2
    start=.88 if profile=='shell' else inner
    initial_integral=(1-3*qeps)*F0*trace*start**3/3
    def integral_rhs(rad,y):
        data=ingredients([rad]); chi=data['chi'][0]
        tau=(1-chi)*trace+chi*data['vac']['tau'][0]
        return [weight(rad)*tau]
    integral=solve_ivp(integral_rhs,(start,radius),[initial_integral],method='DOP853',
                       rtol=2e-12,atol=2e-14,max_step=.0003,dense_output=True)
    def fields(r):
        r=np.atleast_1d(r); data=ingredients(r); chi=data['chi']
        tau=(1-chi)*trace+chi*data['vac']['tau']
        dtau=data['dchi']*(data['vac']['tau']-trace)+chi*data['vac']['dtau']
        current=integral.sol(r)[0]
        if profile=='shell':
            current=np.where(r<start,(1-3*qeps)*trace*r**3/3,current)
        k2=qeps*tau+current/(r**3*data['F'])
        data.update(tau=tau,dtau=dtau,k2=k2,k1=tau-2*k2)
        return data
    # Гамильтонова связь линейна по u=L^-2 и квадрату фазовой скорости.
    t0=(-2*F0/3-eps*F0/factor)*trace*trace
    x2=(t0+center_z**2/2+6*xi*center_z*center_zpp)/(12*F0)
    def geometry_rhs(rad,u):
        d=fields([rad]); F=d['F'][0]; Fr=d['Fr'][0]; Frr=d['Frr'][0]
        a=d['a'][0]; da=d['da'][0]; ca=2*eps*F; C=-2*eps*F/factor
        D=ca*a+2*Fr; Dp=2*eps*(Fr*a+F*da)+2*Frr
        tau=d['tau'][0]; k2=d['k2'][0]
        kinetic=-4*F*tau*k2+6*F*k2*k2+C*tau*tau/2
        aa=kinetic+d['z'][0]**2/2-2*F/rad**2
        bb=2*F/rad**2+ca*a*a/2+d['zp'][0]**2/2+Dp+2*D/rad
        denominator=4*F/rad+D
        return [-2*(aa+bb*u[0])/denominator,
                -2*(d['b'][0]**2/2+bb*u[1])/denominator]
    raw=solve_ivp(geometry_rhs,(start,radius),
                      [1-2*x2*start**2,-center_b[0]**2*start**2/(12*F0)],
                      method='DOP853',rtol=2e-12,atol=2e-14,
                      max_step=.0003,dense_output=True)
    class Geometry:
        y=raw.y
        def sol(self,r):
            r=np.asarray(r); values=raw.sol(r)
            if profile=='shell':
                values[0]=np.where(r<start,1-2*x2*r*r,values[0])
                values[1]=np.where(r<start,0.,values[1])
            return values
    geometry=Geometry()
    base,source=geometry.y[:,-1]
    derivative_squared=(target['L'][0]**-2-base)/source
    if derivative_squared<=0:
        raise ValueError('Для склейки потребовалась отрицательная энергия Ψ.')
    normal_derivative=np.sqrt(derivative_squared)
    return dict(vacuum=vacuum,xi=xi,amplitude=amplitude,radius=radius,
                inner=inner,trace=trace,normal_derivative=normal_derivative,profile=profile,integral=integral,
                geometry=geometry,fields=fields,geometry_rhs=geometry_rhs)


def evaluate_source(source,points=4000):
    r=np.linspace(max(source['inner'],.001),source['radius'],points)
    d=source['fields'](r); eps=source['vacuum']['eps']; xi=source['xi']
    normal_derivative=source['normal_derivative']*d['b']; z=d['z']; zp=d['zp']
    g=source['geometry'].sol(r); u=g[0]+source['normal_derivative']**2*g[1]
    if np.min(u)<=0:
        raise ValueError('Начальный пространственный блок Θ выродился.')
    L=1/np.sqrt(u); x=np.log(L); xp=CubicSpline(r,x)(r,1)
    F=d['F']; ca=2*eps*F; C=-2*eps*F/(1-2*eps)
    tau=d['tau']; k1=d['k1']; k2=d['k2']; a=d['a']
    m=-2*xi*z*(1-eps)/(1-2*eps)
    px=L*(C*tau-4*F*k2); py=L*(2*C*tau-4*F*(k1+k2))
    pz=L*m*tau; pe=ca*a
    hr=px*xp+py/r+pz*zp-CubicSpline(r,px)(r,1)-2*px/r
    inv=1/L**2
    r3=2*(-np.expm1(-2*x)+2*r*xp*inv)/r**2
    kinetic=-4*F*tau*k2+6*F*k2*k2+C*tau*tau/2
    D=pe+2*d['Fr']; Dp=2*eps*(d['Fr']*a+F*d['da'])+2*d['Frr']
    h=kinetic+ca*a*a*inv/2+normal_derivative**2/2-F*r3+zp*zp*inv/2+z*z/2
    h+=inv*(Dp+(2/r-xp)*D)
    edge=vacuum_fields(source['vacuum'],[source['radius']])
    a_integral=CubicSpline(r,a).antiderivative()
    nu=edge['nu'][0]-a_integral(r[-1])+a_integral(r)
    lapse=np.exp(nu); beta=-lapse*r*k2
    charge=4*np.pi*simpson(L*r*r*z*normal_derivative,x=r)
    return dict(r=r,L=L,N=lapse,beta=beta,z=z,zp=zp,v2=normal_derivative,
                k1=k1,k2=k2,pe=pe,tau=tau,hamiltonian=h,momentum=hr,
                charge=float(charge),min_u=float(np.min(u)),
                max_h=float(np.max(np.abs(h[3:-3]))),
                max_hr=float(np.max(np.abs(hr[3:-3]))))
