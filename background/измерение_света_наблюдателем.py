"""Условные измерительные процедуры и численная проверка полного символа.

Ни массивный пакет, ни геометрический базис не объявляются готовым
зеркалом или линейкой. Эти функции проверяют необходимые условия.
"""
import json
from pathlib import Path
import numpy as np
import sympy as s
from scipy.linalg import eigh
from .полный_символ_наблюдателя import (
    full_symbol, scalar_blocks, sample_parameters, common_cone_conditions,
    zero_acceleration_branch, reduced_symbol,
)


def observer_frequency(covector, velocity):
    """−q·U в условном базисе общих физических часов, c=1."""
    v=np.asarray(velocity,dtype=float)
    if v@v >= 1:
        raise ValueError('Массивный наблюдатель требует |v|<1')
    return -(covector[0]+np.dot(covector[1:],v))/np.sqrt(1-v@v)


def project_signal(direction, velocity):
    """Проекции общего нулевого сигнала; измерительная калибровка условна."""
    g=np.diag([-1.,1.,1.,1.]); v=np.asarray(velocity,dtype=float)
    U=np.r_[1.,v]/np.sqrt(1-v@v)
    q=np.r_[1.,np.asarray(direction,dtype=float)]
    energy=-U@g@q
    spatial=q-energy*U
    return np.sqrt(spatial@g@spatial)/energy


def mirror_round_trip(C,v,orientation='parallel'):
    """Двухходовая диагностика при общей материальной калибровке g.

    Зеркало условно удерживается на постоянной собственной длине.
    Его существование не выведено из неизвестного потенциала U(ρ).
    """
    if abs(v)>=min(1,C):
        raise ValueError('Нужна возвращаемость сигнала и массивность часов')
    if orientation=='parallel':
        return (C*C-v*v)/(C*(1-v*v))
    if orientation=='perpendicular':
        return np.sqrt((C*C-v*v)/(1-v*v))
    raise ValueError('Неизвестная ориентация')


def coordinate_speed(v,cplus,clock_scale,length_scale,synchronization=0):
    """dℓ=λ(dx−v dt), dτ=αdt+Bdx: выбранная синхронизация явна."""
    return (length_scale*v+clock_scale*cplus)/(length_scale-synchronization*cplus)


def mode_spectrum(parameters):
    x,block,K,G=scalar_blocks(); c=x['coeff']
    subs={c[a]:b for a,b in parameters.items()}
    kn=np.array(K.subs(subs),dtype=float)
    gn=np.array(G.subs(subs),dtype=float)
    u,vec=eigh(gn,kn)
    residual=max(np.linalg.norm(gn@vec[:,i]-u[i]*kn@vec[:,i])
                 /(1+np.linalg.norm(gn@vec[:,i])) for i in range(3))
    F,ca,cs,cw=[float(parameters[a]) for a in ('F','ca','cs','cw')]
    return dict(scalar_speed_squared=u.tolist(),
                tensor_speed_squared=2*F/(cs-2*F),
                vector_speed_squared=(2*F*cs/(cs-2*F)-cw)/(2*ca),
                kinetic_eigenvalues=np.linalg.eigvalsh(kn).tolist(),
                gradient_eigenvalues=np.linalg.eigvalsh(gn).tolist(),
                relative_eigen_residual=float(residual))


def write_results(path):
    x=full_symbol(); c=x['coeff']; pars=sample_parameters()
    matched=dict(pars)
    base={c[a]:b for a,b in pars.items()}
    for key,value in common_cone_conditions().items():
        matched[str(key)]=value.subs(base)
    rng=np.random.default_rng(7421)
    projection=[]
    for _ in range(100):
        e=rng.normal(size=3); e/=np.linalg.norm(e)
        v=rng.normal(size=3); v*=rng.uniform(0,.98)/np.linalg.norm(v)
        projection.append(abs(project_signal(e,v)-1))
    scan=[]
    for R in (.01,.1,.3,1.,2.):
        local=dict(pars,F=1+.1*R*R,FR=.2*R,As=-1,Bs=-R*R,
                   Cs=.02*R**3,er=.05*R,ek=.03*R*R)
        local['ca']=.2*local['F']
        values={c[a]:b for a,b in local.items()}
        for key,value in common_cone_conditions().items():
            local[str(key)]=value.subs(values)
        scan.append(dict(R=R,**mode_spectrum(local)))
    result=dict(status='полный главный символ; измерительная реализация условна',
        auxiliary_determinant=str(reduced_symbol()['aux_det']),
        general=mode_spectrum(pars),common_cone=mode_spectrum(matched),
        amplitude_scan=scan,
        common_cone_conditions={str(k):str(v) for k,v in common_cone_conditions().items()},
        zero_ca_constraint=str(zero_acceleration_branch()['constraint']),
        projection_max_residual=max(projection),
        round_trip=[dict(C=C,v=v,parallel=mirror_round_trip(C,v),
                        perpendicular=mirror_round_trip(C,v,'perpendicular'))
                    for C in (1.,.8) for v in (0.,.2,.6)],
        missing=['устойчивый материальный эталон длины',
                 'отражающее связанное состояние и его отклик',
                 'полная нелинейная симметрия приборов и фона'])
    Path(path).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


if __name__=='__main__':
    path=Path(__file__).resolve().parents[1]/'вывод_из_симметрии/измерение_света_полный_символ.json'
    print(json.dumps(write_results(path),ensure_ascii=False,indent=2))
