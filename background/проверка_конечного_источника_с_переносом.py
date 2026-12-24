"""Воспроизведение конечного источника и причинной границы пробной ветви."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from .вакуум_с_переносом_тетта import solve_vacuum,vacuum_clock_and_residual
from .конечный_источник_с_переносом import build_source,evaluate_source,vacuum_fields


def run(output,refine=True):
    vacuum=solve_vacuum(eps=1e-8,end=100.)
    basic={k:float(v) for k,v in vacuum.items() if k not in ('outside','inside')}
    basic['min_theta_eigenvalue']=float(np.min(np.linalg.eigvalsh(
        [[2*vacuum['N_h']**2,vacuum['N_h']*vacuum['L_h']],
         [vacuum['N_h']*vacuum['L_h'],vacuum['L_h']**2]])))
    basic['outgoing_horizon_slope']=-vacuum['N_h']*vacuum['j']/vacuum['L_h']
    result=dict(status='проверяемая ветвь допускает причинную границу при конечном заряде',
                coefficients=dict(F='1+xi*|Psi|^2/2',eps=1e-8,
                    dr='-2 Fz (3 eps-2)/(2 eps-1)',
                    At='1+2 eps Fz^2/[F (2 eps-1)]'),
                vacuum=basic,source_families=[],vacuum_checks=[],refinement=[])
    arrays={}
    for rr in [.95,.97,.99,1.0001,1.01,1.1,2.,10.,80.]:
        row=vacuum_clock_and_residual(vacuum,rr)
        row['radius']=rr; result['vacuum_checks'].append(row)
    for xi in [.1,.05,-.05]:
        source=build_source(vacuum,xi=xi); checks=[]
        for n in [2000,4000,8000,16000,24000]:
            state=evaluate_source(source,n)
            checks.append(dict(points=n,hamiltonian_defect=state['max_h'],
                               momentum_defect=state['max_hr'],charge=state['charge']))
        row=dict(xi=xi,radius=source['radius'],amplitude=source['amplitude'],
                 trace_core=source['trace'],normal_derivative_amplitude=source['normal_derivative'],
                 normal_phase_frequency=source['normal_derivative']/source['amplitude'],
                 charge=state['charge'],minimum_spatial_inverse=state['min_u'],
                 minimum_N=float(np.min(state['N'])),checks=checks)
        result['source_families'].append(row)
        arrays[f'xi{xi:g}']=np.vstack([state[k] for k in
            ('r','N','L','beta','z','v2','k1','k2','hamiltonian','momentum')])
    radii=np.r_[np.linspace(.9,.9999,180),np.linspace(1.0001,3,400),np.geomspace(3,100,150)]
    external=vacuum_fields(vacuum,radii)
    arrays['vacuum']=np.vstack([radii,external['nu'],external['L'],external['v'],
                                external['a'],external['j'],external['tau']])
    def outward_delay(start):
        def integrand(rad):
            data=vacuum_clock_and_residual(vacuum,rad)
            return 1/data['outgoing']
        return quad(integrand,start,20,epsabs=1e-7,points=[1.1,2.])[0]
    result['outside_ray_times']=[dict(start=1+delta,observer=20.,time=outward_delay(1+delta))
                                 for delta in [.1,.03,.01,.003,.001]]
    if refine:
        for end,step in [(50.,1e-5),(150.,5e-6)]:
            refined=solve_vacuum(eps=1e-8,end=end,step=step,tolerance=5e-9)
            result['refinement'].append(dict(end=end,step=step,j=refined['j'],
                energy=refined['energy'],N_h=refined['N_h'],L_h=refined['L_h'],
                relative_energy_change=abs(refined['energy']/vacuum['energy']-1)))
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output.with_suffix('.npz'),**arrays)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--no-refine',action='store_true')
    arguments=parser.parse_args()
    run(arguments.output,refine=not arguments.no_refine)
