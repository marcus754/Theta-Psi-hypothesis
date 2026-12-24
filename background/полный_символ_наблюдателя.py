"""Полный главный символ A₂; метки координат не внешнее время.

Норма решена линейно. Все двадцать функций исходного представителя
учтены: U, ell, nu и производные коэффициентов кроме FR имеют меньший
порядок. Пространственный ковектор выбран вдоль оси 3 поворотом базиса.
"""
from functools import lru_cache
import sympy as s


@lru_cache(None)
def full_symbol(direction=(0, 0, 1)):
    w, k = s.symbols('w k', real=True)
    xi = s.Matrix([-w, *[k*s.sympify(v) for v in direction]])
    names = 'F FR ca ct cs cw At As Bt Bs Ct Cs dr dk er ek hr hk'
    coeff = dict(zip(names.split(), s.symbols(names)))
    h = s.zeros(4)
    fields = []
    for a in range(4):
        for b in range(a, 4):
            h[a,b] = h[b,a] = s.Symbol(f'h{a}{b}')
            fields.append(h[a,b])
    p = s.Matrix(s.symbols('p1:4'))
    r, phase = s.symbols('r phase')
    fields += [*p, r, phase]
    dn = s.Matrix([h[0,0]/2, *p])
    nab = s.Matrix(4,4,lambda a,b: xi[a]*dn[b]
                   -(xi[a]*h[b,0]+xi[b]*h[a,0]-xi[0]*h[a,b])/2)
    acc = nab[0,1:4].T
    bb = nab[1:4,1:4]
    th = s.trace(bb)
    shear = (bb+bb.T)/2-th*s.eye(3)/3
    twist = (bb-bb.T)/2
    om = s.Matrix([sum(s.LeviCivita(i,0,a,b)*nab[a,b]/2
                         for a in range(4) for b in range(4))
                    for i in range(1,4)])
    c = coeff
    x2 = xi.dot(xi); tr = s.trace(h); hx = h*xi
    lag = c['F']*(-x2*s.trace(h*h)+x2*tr**2
                     +2*hx.dot(hx)-2*tr*(xi.dot(hx)))/4
    lag += c['FR']*r*(x2*tr-xi.dot(hx))
    lag += (c['ca']*acc.dot(acc)+c['ct']*th**2
            +c['cs']*s.trace(shear.T*shear)
            +c['cw']*s.trace(twist.T*twist))/2
    rt, kt = xi[0]*r, xi[0]*phase
    rx, kx = xi[1:4,0]*r, xi[1:4,0]*phase
    lag += (c['At']*rt**2+c['As']*rx.dot(rx)
            +c['Bt']*kt**2+c['Bs']*kx.dot(kx))/2
    lag += c['Ct']*rt*kt+c['Cs']*rx.dot(kx)
    lag += th*(c['dr']*rt+c['dk']*kt)
    lag += acc.dot(c['er']*rx+c['ek']*kx)
    lag += om.dot(c['hr']*rx+c['hk']*kx)
    matrix = s.hessian(lag, fields)
    gauge = s.zeros(15,4)
    for j in range(4):
        z = s.eye(4)[:,j]
        dh = xi*z.T+z*xi.T
        vals = [dh[a,b] for a in range(4) for b in range(a,4)]
        vals += [xi[i]*z[0] for i in range(1,4)]+[0,0]
        gauge[:,j] = s.Matrix(vals)
    return dict(w=w,k=k,coeff=c,h=h,fields=fields,lag=lag,
                matrix=matrix,gauge=gauge,nab=nab)


@lru_cache(None)
def reduced_symbol():
    """k != 0: h13=h23=h33=p3=0. Четыре связи решаются до спектра.

    p3 фиксирует временную калибровку, три h_i3 — пространственную.
    Остатка калибровки при k!=0 нет. Особые ранги не обращаются.
    """
    x = full_symbol(); fields=x['fields']
    zeros = {s.Symbol(a):0 for a in ('h13','h23','h33','p3')}
    fixed = s.expand(x['lag'].subs(zeros))
    aux = [s.Symbol(a) for a in ('h00','h01','h02','h03')]
    physical = [f for f in fields if f not in zeros and f not in aux]
    haa=s.hessian(fixed,aux)
    hap=s.Matrix([[s.diff(fixed,a,p) for p in physical] for a in aux])
    hpp=s.hessian(fixed,physical)
    # Блок разрежен: сохраняем точные связи и явную область обратимости.
    determinant=s.factor(haa.det())
    solution=haa.inv()*hap
    matrix=(hpp-hap.T*solution).applyfunc(s.factor)
    return dict(**x,aux=aux,physical=physical,auxiliary=haa,
                coupling=hap,aux_det=determinant,reduced=matrix,
                fixed=fixed,aux_solution=-solution)


def scalar_blocks():
    x=reduced_symbol(); p=x['physical']; m=x['reduced']
    # Поляризации h11+h22, r, phase. h11=h22=T/sqrt(2).
    transform=s.zeros(7,3)
    for name in ('h11','h22'):
        transform[p.index(s.Symbol(name)),0]=1/s.sqrt(2)
    transform[p.index(s.Symbol('r')),1]=1
    transform[p.index(s.Symbol('phase')),2]=1
    block=(transform.T*m*transform).applyfunc(s.factor)
    K=(block.diff(x['w'],2)/2).applyfunc(s.factor)
    G=(-block.subs(x['w'],0)/x['k']**2).applyfunc(s.factor)
    return x,block,K,G


def sample_parameters():
    """Регулярный совместный пример, не кандидат завершённой Θ–Ψ."""
    return dict(F=1,FR=s.Rational(1,10),ca=2,ct=-6,cs=6,cw=1,
                At=2,As=-1,Bt=3,Bs=-3,Ct=s.Rational(1,5),
                Cs=0,dr=s.Rational(1,7),dk=s.Rational(1,9),
                er=s.Rational(1,8),ek=s.Rational(1,11),hr=2,hk=3)





@lru_cache(None)
def common_cone_conditions():
    """Не постулат: решение шести условий K=G полного скалярного блока."""
    x,block,K,G=scalar_blocks(); c=x['coeff']; F=c['F']
    eq=(K-G).subs(c['cs'],4*F)
    ct=s.solve(eq[0,0],c['ct'])[0]
    eq=eq.subs(c['ct'],ct)
    keys=[c[a] for a in ('dr','dk','At','Ct','Bt')]
    sol=s.solve([eq[0,1],eq[0,2],eq[1,1],eq[1,2],eq[2,2]],
                keys,dict=True)[0]
    sol.update({c['ct']:ct,c['cs']:4*F,c['cw']:4*F-2*c['ca']})
    return {k:s.factor(v) for k,v in sol.items()}


@lru_cache(None)
def zero_acceleration_branch():
    """ca=0: h00 — множитель, его нельзя обращать. F,k,D != 0.

    Сначала три обратимых сдвига, затем связь h00 и её сохранение.
    Поперечные p без производной по времени остаются эллиптическими
    переменными, кроме дальнейшего вырождения векторного градиента.
    """
    x=full_symbol(); c=x['coeff']; w=x['w']; k=x['k']
    T,r,p,alpha,b=s.symbols('T r phase h00 h03')
    zeros={s.Symbol(a):0 for a in ('h13','h23','h33','p3','h12',
                                  'h01','h02','p1','p2')}
    zeros.update({s.Symbol('h11'):T/s.sqrt(2),s.Symbol('h22'):T/s.sqrt(2)})
    lag=s.expand(x['lag'].subs(zeros).subs(c['ca'],0))
    bs=s.solve(s.diff(lag,b),b)[0]
    lag=s.factor(lag.subs(b,bs))
    constraint=s.factor(s.diff(lag,alpha))
    ts=s.solve(constraint,T)[0]
    reduced=s.factor(lag.subs(T,ts))
    matrix=s.hessian(reduced,(r,p)).applyfunc(s.factor)
    return dict(constraint=constraint,trace_solution=ts,matrix=matrix,
                kinetic=matrix.diff(w,2)/2,
                gradient=-matrix.subs(w,0)/k**2)


if __name__ == '__main__':
    x,block,K,G=scalar_blocks()
    print('aux_det =',x['aux_det'])
    print('physical =',x['physical'])
    print('K =',K)
    print('G =',G)
    print('gauge residual =',set((x['matrix']*x['gauge']).applyfunc(s.simplify)))
