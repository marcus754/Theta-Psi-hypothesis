"""Сферическое сокращение существующего A₂ до выбора лапса и переноса.

Нормировка n решена обратимой рапидностной картой. g — производная форма.
Функции представлены их значениями при амплитуде z; Fz означает dF/dz.
При радиальных и полевых вариациях необходимо восстановить их зависимость
от z. Квадратичная кинетика и канонические импульсы от этого не меняются.
"""

from functools import lru_cache
import sympy as s


@lru_cache(None)
def spherical_lagrangian():
    names='F Fz ca ct cs At As Bt Bs Ct Cs dr dk er ek ell nu U'
    coefficients=dict(zip(names.split(),s.symbols(names)))
    f=coefficients
    k1,k2,zeta,dz,dphi=s.symbols('k1 k2 zeta dz dphi')
    velocities=s.Matrix([k1,k2,zeta,dz,dphi])
    ch,sh=s.symbols('ch sh',real=True)
    eta1,j,z1,phi1,r3=s.symbols('eta1 j z1 phi1 R3')
    acceleration=ch*zeta+sh*(k1+eta1)
    radial=sh*zeta+ch*(k1+eta1)
    angular=ch*k2+sh*j
    expansion=radial+2*angular
    shear=radial-angular
    mz,lz=ch*dz+sh*z1,sh*dz+ch*z1
    mp,lp=ch*dphi+sh*phi1,sh*dphi+ch*phi1
    # Член 2 a eF вынесен: он даёт производную лапса в гамильтониане.
    density=f['F']*(r3-4*k1*k2-2*k2*k2)-2*f['Fz']*(k1+2*k2)*dz
    density+=f['ca']*acceleration**2/2
    density+=(f['cs']-4*f['F'])*shear**2/3
    density+=(f['ct']+8*f['F']/3)*expansion**2/2
    density+=(f['At']*mz*mz+f['As']*lz*lz+f['Bt']*mp*mp+f['Bs']*lp*lp)/2
    density+=f['Ct']*mz*mp+f['Cs']*lz*lp
    density+=expansion*((f['dr']+4*f['Fz'])*mz+f['dk']*mp+f['ell'])
    density-=acceleration*(f['er']*lz+f['ek']*lp)
    density+=f['nu']*mp-f['U']
    matrix=s.hessian(density,list(velocities))
    zero=dict.fromkeys(velocities,0)
    linear=s.Matrix([s.diff(density,v).subs(zero) for v in velocities])
    constant=density.subs(zero)
    return dict(coeff=f,v=velocities,ch=ch,sh=sh,eta1=eta1,j=j,z1=z1,
                phi1=phi1,R3=r3,L=s.expand(density),M=matrix,b=linear,c=constant,
                A=acceleration,B=radial,H=angular,theta=expansion)


def aligned_kinetic():
    x=spherical_lagrangian()
    actual=x['M'].subs({x['ch']:1,x['sh']:0})
    f=x['coeff']
    t=f['ct']+4*f['F']/3
    d=f['dr']+2*f['Fz']
    block=s.Matrix([[t,d,f['dk']],[d,f['At'],f['Ct']],[f['dk'],f['Ct'],f['Bt']]])
    shear=2*(f['cs']-2*f['F'])/3
    # Скорости новой записи: (след, сдвиг, ζ, dz, dφ).
    transformation=s.Matrix([[1,2,0,0,0],[1,-1,0,0,0],
                              [0,0,1,0,0],[0,0,0,1,0],[0,0,0,0,1]])
    separated=s.zeros(5)
    for i,a in enumerate((0,3,4)):
        for j,b in enumerate((0,3,4)):
            separated[a,b]=block[i,j]
    separated[1,1]=shear
    separated[2,2]=f['ca']
    return actual,transformation.T*separated*transformation,block


def aligned_linear():
    x=spherical_lagrangian()
    f=x['coeff']; eta=x['eta1']; z1=x['z1']; phi1=x['phi1']
    actual=x['b'].subs({x['ch']:1,x['sh']:0})
    expected=s.Matrix([
        (f['ct']+2*f['cs']/3)*eta+f['ell'],
        (2*f['ct']-2*f['cs']/3+8*f['F'])*eta+2*f['ell'],
        -f['er']*z1-f['ek']*phi1,
        (f['dr']+4*f['Fz'])*eta,
        f['dk']*eta+f['nu']])
    return actual,expected


def phase_schur():
    _,_,matrix=aligned_kinetic()
    residual=matrix[:2,:2]-matrix[:2,2:3]*matrix[2:3,:2]/matrix[2,2]
    return residual


def aligned_block_inverse():
    _,_,matrix=aligned_kinetic()
    t,d,k=matrix[0,0],matrix[0,1],matrix[0,2]
    a,c,b=matrix[1,1],matrix[1,2],matrix[2,2]
    determinant=t*(a*b-c*c)-d*d*b+2*d*k*c-a*k*k
    adjugate=s.Matrix([[a*b-c*c,k*c-d*b,d*c-k*a],
                       [k*c-d*b,t*b-k*k,d*k-t*c],
                       [d*c-k*a,d*k-t*c,t*a-d*d]])
    return matrix,adjugate,determinant


def curvature_boundary_identity():
    """Переменная F: снятие временной границы в однородном пределе."""
    t=s.symbols('t')
    scale=s.Function('L')(t); lapse=s.Function('N')(t); f=s.Function('F')(t)
    scalar=6*(s.diff(scale,t,2)/(lapse*lapse*scale)
              +s.diff(scale,t)**2/(lapse*lapse*scale**2)
              -s.diff(scale,t)*s.diff(lapse,t)/(lapse**3*scale))
    original=lapse*scale**3*f*scalar
    reduced=(-6*f*scale*s.diff(scale,t)**2
             -6*scale**2*s.diff(f,t)*s.diff(scale,t))/lapse
    boundary=6*f*scale**2*s.diff(scale,t)/lapse
    return s.simplify(original-reduced-s.diff(boundary,t))


def curvature_spatial_identity():
    r=s.symbols('r')
    radius=s.Function('R')(r); ell=s.Function('L')(r)
    radial=s.diff(radius,r)/ell
    scalar=2*(1-radial**2-2*radius*s.diff(radial,r)/ell)/radius**2
    return scalar


def canonical_lapse_shift():
    """Производные N и β в каноническом преобразовании, без их фиксации."""
    p=s.Matrix(s.symbols('px py pe pz pp'))
    w=s.Matrix(s.symbols('k1 k2 zeta dz dphi'))
    qp=s.Matrix(s.symbols('xp yp ep zp phip'))
    n,beta,bp,np,ell,j,f1=s.symbols('N beta bp Np L J F1')
    qdot=n*w+beta*qp+s.Matrix([bp,0,-np/ell,0,0])
    # Исходный FR-блок даёт +2 N J a F1 в лагранжиане.
    remainder=(p.T*qdot)[0]-n*(p.T*w)[0]-2*j*np*f1/ell
    expected=beta*(p.T*qp)[0]+bp*p[0]-np*(p[2]+2*j*f1)/ell
    return s.expand(remainder-expected)


def asymptotic_charge():
    """Изолированная асимптотически согласованная ветвь, Ψ быстро убывает."""
    r,f,ca,al,an=s.symbols('r F ca aL aN',positive=True)
    lapse=1+an/r
    peta=4*s.pi*r*r*ca*s.diff(lapse,r)/lapse
    eh=16*s.pi*f*al
    energy=s.limit(eh-lapse*peta,r,s.oo)
    weak=s.simplify(energy.subs(an,-al)-4*s.pi*(4*f-ca)*al)
    return energy,weak
