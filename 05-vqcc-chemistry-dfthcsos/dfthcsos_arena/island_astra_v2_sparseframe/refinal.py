"""Rank selection on the new integer trajectory with orthogonal gauge polishing."""
import json,importlib.util
from pathlib import Path
import numpy as np
from mathframe import (N,D,reference,sample,decode,encode,project,gram_error,metric,rotate_project,HERE)
from tangent import cg_refit
from fit import merge_order,share,evaluate,fixed_gap
from descent import word_opt
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

def polish(w,o,steps=9):
    # Reuse the read-only local Apache 2.0 Jacobi sweeper. Orthogonal
    # rotations of [w ; H2_I] preserve X.T X and X.T o exactly.
    spec=importlib.util.spec_from_file_location('jacobi',HERE.parent/'island_astra_real_femoco/rotation.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    a,h,log=module.optimize(w,o+w.sum(1),sweeps=steps)
    return a,h-a.sum(1),list(map(float,log))

def price(shape,eff,bits=10,j=3,angles=55850):
    m=SpinFreeData_V1(*shape,76,10,bits)
    o=m.outer_state_prep_qubit_cost();i=m.inner_state_prep_qubit_cost()
    t=m.outer_state_prep()+m.inner_state_prep()+m.givens_rotations()+angles
    q=o['persistent']+i['persistent']+j*bits+max(o['temporary'],i['temporary'],128-12-j*bits)
    return dict(predicted_T=t,predicted_Q=q,predicted_score=float(eff*t*q))

def main():
    t,h,g=reference()
    x=np.load('cg10.npz')
    z=x['words'];w=x['w'];o=x['o'];tree=x['tree']
    results=[]
    for c in [34,31,29,30,32]:
        v=decode(z,tree,10).reshape(*w.shape[:2],N)
        if c<34:
            wc,oc=rotate_project(v,w,o,c)
            wc,hist=cg_refit(t,v,wc,nsteps=10,ridge=.00024)
        else:
            wc,oc=w,o;hist=[]
        ww,oo,log=polish(wc,oc,11)
        print('sweep',c,log[0],log[-1],flush=True)
        for cutoff in (0.,.00005):
            a=np.where(abs(ww)<cutoff,0.,ww)
            tag=f"rank_{c}_{int(cutoff*1.e6)}"
            m=evaluate(t,h,g,z,tree,10,a,oo,tag+'.npz')
            m.update(price(a.shape,m['lambda_eff']))
            m.update(filename=tag+'.npz',cutoff=cutoff,rotations=log,trajectory=hist)
            print('price',tag,m['predicted_score'],flush=True)
            results.append(m)
            Path('ranks.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()
