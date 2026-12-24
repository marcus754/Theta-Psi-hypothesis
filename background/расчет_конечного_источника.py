"""Воспроизводимое продолжение стационарных источников существующего A₂."""

import argparse
import json
from pathlib import Path
import numpy as np
from .конечный_источник_тетта import solve, summary
from .характеристики_конечного_источника import diagnostics


def family(xi,eps,limit=2.,tol=2e-7,outer=100.):
    previous=None; current=0.; step=.1; records=[]; profiles={}
    failures=[]
    while current<limit-1e-9:
        target=min(current+step,limit)
        extent=outer
        if previous is not None:
            decay=np.sqrt(max(1-previous.p[0]**2,1e-10))
            extent=min(outer,max(50.,30/decay))
        try:
            result=solve(target,xi,eps,extent,tol,previous)
        except (np.linalg.LinAlgError,FloatingPointError,ValueError) as error:
            failures.append(dict(zc=target,step=step,message=str(error),
                                 status='сбой пробного шага продолжения'))
            print(json.dumps(failures[-1],ensure_ascii=False),flush=True)
            if step>.0063:
                step/=2
                continue
            break
        if not result.success:
            failures.append(dict(zc=target,step=step,message=result.message,
                                 max_defect=float(np.max(result.rms_residuals)),
                                 nodes=int(result.x.size),
                                 defect_radius=float(result.x[np.argmax(result.rms_residuals)])))
            if step>.0063:
                step/=2
                continue
            break
        item=summary(result,xi,eps)
        item.update(diagnostics(result,xi,eps))
        item.update(xi=xi,eps=eps,outer=extent,inner=float(result.x[0]))
        # Сходимость к желаемой безузловой ветви проверяется явно.
        if np.min(result.y[3]) < -1e-9:
            failures.append(dict(zc=target,message='переход на ветвь с узлами'))
            break
        records.append(item)
        tag=f'xi{xi:g}_z{target:.5f}'
        profiles[tag]=np.vstack((result.x,result.y))
        print(json.dumps(item,ensure_ascii=False),flush=True)
        previous=result; current=target
        if current>=.6:
            step=min(step,.05)
        if current>=1.2:
            step=min(step,.05)
    return dict(xi=xi,eps=eps,solutions=records,failures=failures),profiles,previous


def convergence(previous,zc,xi,eps):
    baseline=summary(previous,xi,eps)
    outputs=[]
    inside=previous.x[0]
    for outer,tol,inner in [(100.,2e-8,inside),(140.,2e-8,inside/2)]:
        result=solve(zc,xi,eps,outer,tol,previous,inner)
        row=dict(outer=outer,tolerance=tol,inner=inner,success=bool(result.success))
        if result.success:
            row.update(summary(result,xi,eps))
            row.update(diagnostics(result,xi,eps))
            row['relative_energy_change']=abs(row['energy']/baseline['energy']-1)
            row['relative_charge_change']=abs(row['charge']/baseline['charge']-1)
        else:
            row['message']=result.message
        outputs.append(row)
    return outputs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit',type=float,default=2.)
    parser.add_argument('--xi',type=float,nargs='+',default=[.1,.05,-.05])
    parser.add_argument('--eps',type=float,default=1e-8)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    output=dict(status='стационарная пробная ветвь; центральная граница не доказана',
                F_infinity=1,mass_parameter=1,d_r='-4 F_z',
                requested_central_amplitude=args.limit,families=[])
    profiles={}
    for xi in args.xi:
        group,states,last=family(xi,args.eps,args.limit)
        if last is not None:
            group['convergence']=convergence(last,group['solutions'][-1]['zc'],xi,args.eps)
        output['families'].append(group); profiles.update(states)
        args.output.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
        np.savez_compressed(args.output.with_suffix('.npz'),**profiles)


if __name__=='__main__':
    main()
