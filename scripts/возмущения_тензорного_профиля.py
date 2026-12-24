"""Невязки тензорных уравнений и конечный набор несферических вариаций.

Вход — JSON из связанный_тензорный_профиль.py. Полный спектр не вычисляется.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.special import roots_legendre
from связанный_тензорный_профиль import Profile


def tensor_residual(data):
    """Уравнения Эйлера для a,b с производными до четвёртого порядка."""
    r = sp.Symbol('r',positive=True)
    aa = sp.symbols('a:5'); bb = sp.symbols('b:5'); uu = sp.symbols('u:3')
    rp = sp.Symbol('rp')
    a,ap,app = aa[:3]; b,bp,bpp = bb[:3]; u,up = uu[:2]
    s,dt,dr = sp.exp(-u),sp.exp(2*a),sp.exp(2*(a+b))
    gx = dr*(2*ap**2+(ap+bp)**2)+4*dt*b**2/r**2
    hx = (2*((ap/r+2*b/r**2)**2+(ap/r)**2+app**2)
          +2*((ap+bp)/r-2*b/r**2)**2+(app+bpp)**2+4*b**2/r**4
          +4*(dt/dr+dr/dt)*(bp/r-b/r**2)**2)
    density = r**2*(s*(dr*(up**2+rp**2)+gx)/2+data.get('zeta',1.)*hx/2+(2*a*a+(a+b)**2)**2)
    def derivative(expr):
        answer = sp.diff(expr,r)
        for variables in (aa,bb,uu):
            answer += sum(sp.diff(expr,q)*qp for q,qp in zip(variables[:-1],variables[1:]))
        return answer
    equations = []
    for block in (aa,bb):
        equations.append((sp.diff(density,block[0])-derivative(sp.diff(density,block[1]))
                          +derivative(derivative(sp.diff(density,block[2]))))/r**2)
    evaluate = sp.lambdify((r,*aa,*bb,*uu,rp),equations,'numpy',cse=True)
    model = Profile(data['charge'],data['basis'],1200,data['width_min'],data['width_max'],data.get('zeta',1.))
    coefficients = np.array(data['coefficients']).reshape(4,-1)
    y = model.y[:,None]
    k = 1/np.geomspace(data['width_min'],data['width_max'],data['basis'])[None,:]**2
    base = np.exp(-k*y*y/2)
    derivatives = [base,-k*y*base,(k*k*y*y-k)*base,
                   (3*k*k*y-k**3*y**3)*base,(3*k*k-6*k**3*y*y+k**4*y**4)*base]
    av = [model.xscale*(v@coefficients[2])/model.length**j for j,v in enumerate(derivatives)]
    bv = []
    for j in range(5):
        value = y*y*derivatives[j]
        if j>=1: value = value+2*j*y*derivatives[j-1]
        if j>=2: value = value+j*(j-1)*derivatives[j-2]
        bv.append(model.xscale*(value@coefficients[3])/model.length**j)
    fields = model.fields(coefficients.ravel())
    residuals = evaluate(model.r,*av,*bv,*fields[1],fields[0][1])
    source = np.exp(-fields[1][0])*(fields[1][1]**2+fields[0][1]**2)
    denominator = np.sqrt(model.volume@(source**2))
    gradient = model.gradient(coefficients.ravel())*model.charge
    for block,(res,basis) in enumerate(zip(residuals,(model.base,model.bbase)),start=2):
        projected = model.xscale*(basis.T@(model.volume*res))
        target = gradient[block*model.count:(block+1)*model.count]
        if not np.allclose(projected,target,atol=2e-13,rtol=2e-5):
            raise AssertionError('Невязка не воспроизводит вариацию энергии')
    return {name:float(np.sqrt(model.volume@(res**2))/denominator)
            for name,res in zip(('a_relative_residual','b_relative_residual'),residuals)}


class AngularEnergy:
    def __init__(self,data,nr=320,nt=6,nphi=8):
        self.model = Profile(data['charge'],data['basis'],100,data['width_min'],data['width_max'],data.get('zeta',1.))
        self.blocks = np.array(data['coefficients']).reshape(4,-1)
        self.length = self.model.length
        self.k = 1/(self.length*np.geomspace(data['width_min'],data['width_max'],data['basis']))**2
        rn,rw = roots_legendre(nr); mu,mw = roots_legendre(nt)
        radius = (rn+1)*4*data['width_max']*self.length
        rw = rw*4*data['width_max']*self.length*radius**2
        phi = np.arange(nphi)*2*np.pi/nphi
        rr,mm,pp = np.meshgrid(radius,mu,phi,indexing='ij')
        self.xyz = np.stack([rr*np.sqrt(1-mm*mm)*np.cos(pp),
                             rr*np.sqrt(1-mm*mm)*np.sin(pp),rr*mm],axis=-1).reshape(-1,3)
        self.weights = np.broadcast_to((rw[:,None,None]*mw[None,:,None]*2*np.pi/nphi),rr.shape).ravel()
        self.identity = np.eye(3)
        self.matrices = [np.diag([1.,-1.,0.])/np.sqrt(2),np.diag([1.,1.,-2.])/np.sqrt(6)]
        for i,j in ((0,1),(0,2),(1,2)):
            matrix = np.zeros((3,3)); matrix[i,j]=matrix[j,i]=1/np.sqrt(2)
            self.matrices.append(matrix)
        self.extra = [self.scalar(self.xyz,np.array([1/(self.length*width)**2]),np.array([.01]))
                      for width in (.3,1.)]
        self.baseline = [self.scalar(self.xyz,self.k,self.blocks[i]*scale)
                         for i,scale in ((0,self.model.rscale),(1,self.model.height))]
        self.tensor_baseline = self.tensor(self.xyz)

    def scalar(self,xyz,k,coeff):
        rr = np.sum(xyz*xyz,axis=1)
        base = np.exp(-rr[:,None]*k/2)*coeff
        v = base.sum(axis=1); d1 = base@k; d2 = base@(k*k)
        grad = -d1[:,None]*xyz
        hess = d2[:,None,None]*xyz[:,:,None]*xyz[:,None,:]-d1[:,None,None]*self.identity
        return v,grad,hess

    def tensor(self,xyz):
        av,ag,ah = self.scalar(xyz,self.k,self.blocks[2]*self.model.xscale)
        bv,bg,bh = self.scalar(xyz,self.k,self.blocks[3]*self.model.xscale/self.length**2)
        outer = xyz[:,:,None]*xyz[:,None,:]
        X = av[:,None,None]*self.identity+bv[:,None,None]*outer
        g = np.empty((len(xyz),3,3,3)); h = np.empty((len(xyz),3,3,3,3))
        for i in range(3):
            for j in range(3):
                polynomial_grad = xyz[:,j,None]*self.identity[i]+xyz[:,i,None]*self.identity[j]
                polynomial_hess = np.outer(self.identity[i],self.identity[j])+np.outer(self.identity[j],self.identity[i])
                g[:,i,j] = ag*(i==j)+bg*outer[:,i,j,None]+bv[:,None]*polynomial_grad
                h[:,i,j] = (ah*(i==j)+bh*outer[:,i,j,None,None]
                            +bg[:,:,None]*polynomial_grad[:,None,:]
                            +polynomial_grad[:,:,None]*bg[:,None,:]+bv[:,None,None]*polynomial_hess)
        return X,g,h

    def energy(self,parameters):
        scalars = []
        for i in range(2):
            if parameters[i] == 0:
                scalars.append(self.baseline[i]); continue
            dilation = np.exp(parameters[i]*np.array([-.5,-.5,1.]))
            v,g,h = self.scalar(self.xyz*dilation,self.k,self.blocks[i]*[self.model.rscale,self.model.height][i])
            scalars.append((v,g*dilation,h*dilation[None,:,None]*dilation[None,None,:]))
        if parameters[2] == 0:
            X,gX,hX = (a.copy() for a in self.tensor_baseline)
        else:
            dilation = np.exp(parameters[2]*np.array([-.5,-.5,1.]))
            X,gX,hX = self.tensor(self.xyz*dilation)
            gX *= dilation
            hX *= dilation[None,None,None,:,None]*dilation[None,None,None,None,:]
        for j,amount in enumerate(parameters[3:]):
            if amount == 0: continue
            matrix = self.matrices[j%5]
            v,g,h = self.extra[j//5]
            X += amount*v[:,None,None]*matrix
            gX += amount*matrix[None,:,:,None]*g[:,None,None,:]
            hX += amount*matrix[None,:,:,None,None]*h[:,None,None,:,:]
        (R,gR,_),(u,gu,hu) = scalars
        eigen,vectors = np.linalg.eigh(X)
        D = (vectors*np.exp(2*eigen)[:,None,:])@vectors.transpose(0,2,1)
        Di = (vectors*np.exp(-2*eigen)[:,None,:])@vectors.transpose(0,2,1)
        s = np.exp(-u)
        gradients = np.concatenate([gu[:,None,:],gX.reshape(-1,9,3)],axis=1)
        hessians = np.concatenate([hu[:,None,:,:],hX.reshape(-1,9,3,3)],axis=1)
        spatial = np.einsum('nfi,nij,nfj->n',gradients,D,gradients)
        regular = np.einsum('nij,nfjk,nkl,nfli->n',D,hessians,Di,hessians,optimize=True)
        matter = np.einsum('ni,nij,nj->n',gR,D,gR)+R*R+R**4/2
        vu = sum(2*u**n/float(math.factorial(n)) for n in range(4,24,2))
        potential = vu+np.sum(X*X,axis=(1,2))**2
        integral = self.weights@(R*R/s)
        return self.model.charge**2/(2*integral)+self.weights@(s*(spatial+matter)/2+self.model.zeta*regular/2+potential)

    def check(self,step=.002):
        n = 13; zero = np.zeros(n); e0 = self.energy(zero)
        hessian = np.zeros((n,n)); slope = np.zeros(n)
        for i in range(n):
            ei = np.eye(n)[i]*step
            plus,minus = self.energy(ei),self.energy(-ei)
            slope[i] = (plus-minus)/(2*step)
            hessian[i,i] = (plus+minus-2*e0)/step**2
            for j in range(i):
                ej = np.eye(n)[j]*step
                value = (self.energy(ei+ej)-self.energy(ei-ej)-self.energy(-ei+ej)+self.energy(-ei-ej))/(4*step**2)
                hessian[i,j]=hessian[j,i]=value
        eigen = np.linalg.eigvalsh(hessian)
        return dict(step=step,energy=float(e0),slope_max=float(np.max(np.abs(slope))),
                    eigenvalues=eigen.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile')
    parser.add_argument('--radial',type=int,default=320)
    parser.add_argument('--polar',type=int,default=6)
    parser.add_argument('--azimuth',type=int,default=8)
    parser.add_argument('--step',type=float,default=.002)
    args = parser.parse_args()
    data = json.loads(Path(args.profile).read_text())
    print(json.dumps(tensor_residual(data),ensure_ascii=False),flush=True)
    model = AngularEnergy(data,args.radial,args.polar,args.azimuth)
    print(json.dumps(model.check(args.step),ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
