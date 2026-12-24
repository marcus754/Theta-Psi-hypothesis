"""Вариационный сферический профиль нового кандидата; не доказательство устойчивости.

Безразмерные коэффициенты m=c=A=ζ=Λ⁴=λX=λΨ=1.
X=a(r)I+b(r)nnᵀ, w=0. Четыре независимых радиальных функции.
Производные энергии вычисляются комплексным шагом, без разностной энергии.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from scipy.special import roots_legendre


class Profile:
    def __init__(self, charge=5., count=8, points=600, width_min=.25, width_max=6., zeta=1.):
        self.charge, self.count = charge, count
        self.zeta = zeta
        a0 = .75
        b0 = 1/(12*np.sqrt(2)*np.pi**1.5)
        self.length = 2*a0/(b0*charge)
        self.height = charge/(3*np.pi**1.5*self.length)
        self.xscale = self.height**2
        nodes, weights = roots_legendre(points)
        self.y = (nodes+1)*4*width_max
        self.volume = weights*4*width_max*4*np.pi*self.y**2*self.length**3
        widths = np.geomspace(width_min, width_max, count)
        self.widths = widths
        y = self.y[:, None]
        k = 1/widths[None, :]**2
        base = np.exp(-k*y*y/2)
        self.base = base
        self.deriv = -k*y*base/self.length
        self.second = (k*k*y*y-k)*base/self.length**2
        self.bilap = (15*k*k-10*k**3*y*y+k**4*y**4)*base/self.length**4
        # b=O(r²) обеспечивает регулярность тензора в центре.
        self.bbase = y*y*base
        self.bderiv = (2*y-k*y**3)*base/self.length
        self.bsecond = (2-5*k*y*y+k*k*y**4)*base/self.length**2
        self.r = self.y*self.length
        self.outer_radius = 8*width_max*self.length
        self.rscale = np.sqrt(charge)/self.length**1.5

    def fields(self, coefficients):
        blocks = coefficients.reshape(4, self.count)
        result = []
        for i, scale in enumerate([self.rscale,self.height,self.xscale,self.xscale]):
            matrices = (self.bbase,self.bderiv,self.bsecond) if i == 3 else (self.base,self.deriv,self.second)
            result.append(tuple(scale*(matrix@blocks[i]) for matrix in matrices))
        return result

    def parts(self, coefficients, excess=False):
        (R,Rp,_),(u,up,upp),(a,ap,app),(b,bp,bpp) = self.fields(coefficients)
        r = self.r
        s = np.exp(-u)
        dt, dr = np.exp(2*a), np.exp(2*(a+b))
        integral = self.volume@(R*R/s)
        matter_space = s*(dr*Rp*Rp/2+R*R/2+R**4/4)
        u_space = s*dr*up*up/2+self.zeta*(upp*upp+2*(up/r)**2)/2
        x_gradient = dr*(2*ap*ap+(ap+bp)**2)+4*dt*b*b/r**2
        # Σa tr(D Ha D⁻¹Ha), ортонормированный базис симметричных X.
        x_hessian = (2*((ap/r+2*b/r**2)**2+(ap/r)**2+app**2)
                     +2*((ap+bp)/r-2*b/r**2)**2+(app+bpp)**2
                     +4*(b/r**2)**2
                     +4*(dt/dr+dr/dt)*(bp/r-b/r**2)**2)
        x_space = s*x_gradient/2+self.zeta*x_hessian/2
        # Ряд исключает потерю точности cosh(u)-1-u²/2 около вакуума.
        vu = sum(2*u**n/float(math.factorial(n)) for n in range(4,32,2))
        large = np.abs(u) >= .5
        vu[large] = 2*(np.cosh(u[large])-1)-u[large]**2
        vx = (2*a*a+(a+b)**2)**2
        # E−Q непосредственно: не вычитать близкие полные энергии.
        binding_terms = (self.charge-integral)**2/(2*integral)+self.volume@(
            s*(dr*Rp*Rp/2+R**4/4)-R*R*np.sinh(u)+u_space+x_space+vu+vx)
        total = binding_terms if excess else self.charge+binding_terms
        return total, integral, (R,u,a,b,s,dt,dr)

    def objective(self, coefficients):
        return self.parts(coefficients,excess=True)[0]/self.charge

    def gradient(self, coefficients):
        result = np.empty(len(coefficients))
        for i in range(len(coefficients)):
            shifted = np.asarray(coefficients,dtype=complex)
            shifted[i] += 1e-25j
            result[i] = self.objective(shifted).imag/1e-25
        return result

    def initial(self):
        result = np.zeros((4,self.count))
        result[0] = np.linalg.lstsq(self.base,np.pi**(-.75)*np.exp(-self.y**2/2),rcond=None)[0]
        result[1] = np.linalg.lstsq(self.base,np.exp(-self.y**2),rcond=None)[0]
        return result.ravel()

    def check(self):
        """Независимая разностная проверка производной и тензорного Гессиана."""
        start = self.initial()
        direction = np.random.default_rng(17).normal(size=len(start))
        direction /= np.linalg.norm(direction)
        exact = self.gradient(start)@direction
        estimates = [(self.objective(start+h*direction)-self.objective(start-h*direction))/(2*h)
                     for h in (1e-5,1e-6,1e-7)]
        if not any(np.isclose(fd,exact,rtol=1e-5,atol=1e-8) for fd in estimates):
            fd = estimates[-1]
            raise AssertionError(('Производная энергии',fd,exact))
        radius, step = .7, 1e-4
        center = np.array([0.,0.,radius])
        def tensor(point):
            rr = point@point
            return np.exp(-rr)*np.eye(3)+np.exp(-2*rr)*np.outer(point,point)
        hessian = np.empty((3,3,3,3))
        for i in range(3):
            ei = np.eye(3)[i]*step
            for j in range(3):
                ej = np.eye(3)[j]*step
                hessian[:,:,i,j] = (tensor(center+ei+ej)-tensor(center+ei-ej)
                                    -tensor(center-ei+ej)+tensor(center-ei-ej))/(4*step**2)
        av = np.exp(-radius**2)
        bv = radius**2*np.exp(-2*radius**2)
        ap = -2*radius*av
        app = (4*radius**2-2)*av
        bp = (2*radius-4*radius**3)*np.exp(-2*radius**2)
        bpp = (2-20*radius**2+16*radius**4)*np.exp(-2*radius**2)
        dt, dr = np.exp(2*av), np.exp(2*(av+bv))
        diagonal = np.array([dt,dt,dr])
        direct = np.sum(hessian**2*(diagonal[:,None]/diagonal[None,:])[None,None,:,:])
        formula = (2*((ap/radius+2*bv/radius**2)**2+(ap/radius)**2+app**2)
                   +2*((ap+bp)/radius-2*bv/radius**2)**2+(app+bpp)**2
                   +4*(bv/radius**2)**2+4*(dt/dr+dr/dt)*(bp/radius-bv/radius**2)**2)
        if not np.isclose(direct,formula,rtol=2e-6):
            raise AssertionError(('Тензорный Гессиан',direct,formula))

    def report(self, result):
        energy, integral, (R,u,a,b,s,dt,dr) = self.parts(result.x)
        n = len(result.x)
        hessian = np.empty((n,n))
        for i in range(n):
            step = np.zeros(n); step[i] = 1e-4
            hessian[:,i] = (self.gradient(result.x+step)-self.gradient(result.x-step))/(2e-4)
        eigenvalues = np.linalg.eigvalsh((hessian+hessian.T)/2)
        omega = self.charge/integral
        (_,Rp,Rpp),(_,up,upp),(_,ap,_),(_,bp,_) = self.fields(result.x)
        r_residual = -s*dr*(Rpp+(2/self.r-up+2*ap+2*bp)*Rp)+s*(R+R**3)-omega**2*R/s
        r_scale = np.sqrt(self.volume@((1-omega**2)*R)**2)
        blocks = result.x.reshape(4,self.count)
        bilap_u = self.height*(self.bilap@blocks[1])
        x_gradient = dr*(2*ap*ap+(ap+bp)**2)+4*dt*b*b/self.r**2
        source = s*(dr*Rp*Rp/2+R*R/2+R**4/4+x_gradient/2)+omega**2*R*R/(2*s)
        u_residual = (self.zeta*bilap_u-s*dr*(upp+(2/self.r+2*ap+2*bp)*up)
                      +s*dr*up*up/2+2*(np.sinh(u)-u)-source)
        # Достаточное условие Харди для всех угловых вариаций w и фазы.
        lower = min(1.,float(np.min(s*np.minimum(dt,dr))))
        negative = float(np.max(self.r**2*omega**2*R**2/(s*np.minimum(dt,dr))))
        # Исходящий радиальный фронт при w=0: dr/dt=exp(−u+a+b), c=1.
        optical = np.exp(u-a-b)
        excess_time = np.sum(self.volume/(4*np.pi*self.r**2)*(optical-1))
        detector = 200.
        dn,dw = roots_legendre(600)
        dy = ((dn+1)*detector/2/self.length)[:,None]
        dbase = np.exp(-dy*dy/(2*self.widths[None,:]**2))
        du = self.height*(dbase@blocks[1])
        dxr = self.xscale*(dbase@blocks[2]+(dy*dy*dbase)@blocks[3])
        delay_detector = np.dot(dw,np.expm1(du-dxr))*detector/2
        density_matter = omega**2*R*R/(2*s)+s*(dr*Rp*Rp/2+R*R/2+R**4/4)
        return dict(charge=self.charge,basis=self.count,points=len(self.r),zeta=self.zeta,
                    success=bool(result.success),message=str(result.message),
                    energy=float(energy),binding=float(self.charge-energy),omega=float(omega),
                    gradient_max=float(np.max(np.abs(self.gradient(result.x)))),
                    projected_hessian_min=float(eigenvalues[0]),
                    projected_hessian_max=float(eigenvalues[-1]),
                    s_min=float(np.min(s)),x_radial_max=float(np.max(np.abs(a+b))),
                    x_transverse_max=float(np.max(np.abs(a))),
                    hardy_ratio=4*negative/lower,
                    potential_series_max_u=float(np.max(np.abs(u))),
                    outgoing_speed_min=float(np.min(1/optical)),
                    outgoing_delay=float(excess_time),
                    outward_boundary=float(self.outer_radius),
                    detector_radius=detector,
                    delay_to_detector=float(delay_detector),
                    travel_time_to_detector=float(detector+delay_detector),
                    matter_density_max=float(np.max(density_matter)),
                    charge_rms_radius=float(np.sqrt(self.volume@(self.r**2*R*R/s)/integral)),
                    r_equation_relative_residual=float(np.sqrt(self.volume@(r_residual**2))/r_scale),
                    u_equation_relative_residual=float(np.sqrt(self.volume@(u_residual**2))/np.sqrt(self.volume@(source**2))),
                    coefficients=result.x.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--charge',type=float,default=5.)
    parser.add_argument('--basis',type=int,default=8)
    parser.add_argument('--points',type=int,default=600)
    parser.add_argument('--width-min',type=float,default=.25)
    parser.add_argument('--width-max',type=float,default=6.)
    parser.add_argument('--output',help='Сохранить численный результат в JSON')
    parser.add_argument('--input',help='Уточнить ранее сохранённые коэффициенты того же базиса')
    parser.add_argument('--tensor-scale',type=float,default=100.)
    parser.add_argument('--zeta',type=float,default=1.,help='0 — локальное действие, 1 — прежний кандидат')
    parser.add_argument('--trace',action='store_true',help='Проверить время выхода прямым интегрированием фронта')
    args = parser.parse_args()
    model = Profile(args.charge,args.basis,args.points,args.width_min,args.width_max,args.zeta)
    model.check()
    initial = model.initial()
    if args.input:
        saved = json.loads(Path(args.input).read_text())
        for key in ('charge','basis','width_min','width_max'):
            if saved[key] != getattr(args,key):
                raise ValueError('Несовпадение параметра '+key)
        initial = np.array(saved['coefficients'])
    scaling = np.ones(4*args.basis); scaling[2*args.basis:] = args.tensor_scale
    result = minimize(lambda z:model.objective(z*scaling),initial/scaling,
                      jac=lambda z:model.gradient(z*scaling)*scaling,method='BFGS',
                      options=dict(gtol=2e-10,maxiter=1800))
    result.x *= scaling
    report = model.report(result)
    if args.trace:
        blocks = result.x.reshape(4,args.basis)
        def front(time,radius):
            y = radius[0]/model.length
            basis = np.exp(-y*y/(2*model.widths**2))
            exponent = -model.height*(basis@blocks[1])+model.xscale*(basis@blocks[2]+y*y*(basis@blocks[3]))
            return [np.exp(exponent)]
        def arrival(time,radius):
            return radius[0]-report['detector_radius']
        arrival.terminal = True
        ray = solve_ivp(front,(0,1.1*report['travel_time_to_detector']),[0.],
                        events=arrival,rtol=1e-10,atol=1e-11,max_step=.1)
        report['ray_arrival_time'] = float(ray.t_events[0][0]) if len(ray.t_events[0]) else None
        report['ray_solver_success'] = bool(ray.success)
    report.update(width_min=args.width_min,width_max=args.width_max)
    rendered = json.dumps(report,ensure_ascii=False,indent=2)
    if args.output:
        Path(args.output).write_text(rendered+'\n',encoding='utf-8')
    print(rendered)


if __name__ == '__main__':
    main()
