# SPDX-License-Identifier: Apache-2.0
"""Paired shape screen with identical no-code progressive rounding before spending more code capacity."""
import json,sys,time,math,hashlib
from pathlib import Path
import numpy as np
from stable import optimize,T,problem,step,N,decode,exact
from witness import lower
from recode import ranks
from dfthcsos import verify as official

def study():
    start=time.time()
    T.cuda.set_per_process_memory_fraction(.29)
    G=problem()['G']; records=[]
    # Magnitudes below the retained positive spectrum, including the negative tail.
    a=np.linalg.eigvalsh(G)
    for c in [54,56,52,55,53,62]:
        src=f'cone{c}.npz';z=np.load(src);v=z['v'];w=z['w'];r,b,_=w.shape
        name='sweep'+str(c)
        costs=official.heuristic_costs(76,r,b,c,7)
        q=costs['qubits']+35
        row=dict(shape=[r,b,c],Q=q,preparation_plus_givens=costs['toffoli'],addresses=N+r*b,
           banks=math.ceil((N+r*b)/16),psd_floor_mHa=1000*float(np.linalg.norm(a[:-r*c])),
           cone_mHa=1000*exact(v,w,G),ccx_cap_233M_at_46_865=math.floor((233000000/(q*46.865)-costs['toffoli'])/2),
           projected_at_2850_and_46_865=46.865*q*(costs['toffoli']+5700))
        print('shape',row,flush=True)
        if not Path(name+'_two.npz').exists():
            optimize(src,name,'none',45,20,'probe',1)
        d=np.load(name+'_two.npz')
        u=decode(d['words']*step,d['tree']).reshape(v.shape)
        row.update(rounded_mHa=1000*exact(u,d['W'],G),lower=lower(u,G,steps=65),
          words_sha256=hashlib.sha256(d['words'].tobytes()).hexdigest())
        records.append(row)
        Path('neighbors.json').write_text(json.dumps(records,indent=2))
        print('record',row,round(time.time()-start,1),flush=True)
    return records
if __name__=='__main__':study()
