# SPDX-License-Identifier: Apache-2.0
"""All requested shapes, actual SpinFreeData_V1 charges, and PSD rank obstruction."""
from dfthcsos.verify import heuristic_costs,KEEP_BITS
import numpy as np,math,itertools,csv,gzip,json
f=np.load('reference.npz')
d=f['d'];negative=np.square(np.minimum(0,d)).sum()
tail=np.sqrt(np.cumsum(np.maximum(0,d[::-1])**2)[::-1]+negative)
lb=math.sqrt(-float(f['g0'])*3.914898)
r0=46.862097009445804
tot=0;bad=0;can=0;qmin=1e9;qmax=0
with gzip.open('grid.csv.gz','wt',newline='') as stream:
    writer=csv.writer(stream)
    writer.writerow(['R','B','C','brot','J','addresses','loaders','selection','width_min','Q_total','T_heur','PSD_bound_mHa','rank_impossible','max_C_243996_lb','max_C_215_lb','max_C_215_guarded'])
    for R,B,C,b in itertools.product(range(7,11),range(80,151),range(28,57),range(6,9)):
        x=heuristic_costs(76,R,B,C,b)
        num=76+R*B
        sel=(num-1).bit_length()
        for J in range(3,7):
            assert x['temporary_qubits']>=128-sel-b*J
            Q=x['qubits']+b*J
            T=x['toffoli']
            def maxC(c,l):return math.ceil((c/l/Q-T)*.5)-1
            invalid=bool(tail[R*C]>.02)
            tot+=1;bad+=int(invalid);can+=int(not invalid)
            qmin=min(qmin,Q);qmax=max(qmax,Q)
            writer.writerow([R,B,C,b,J,num,math.ceil(75/J),sel,sel+b*J,Q,T,1000*tail[R*C],int(invalid),maxC(243996000,lb),maxC(215000000,lb),maxC(215000000,r0)])
res=dict(tested=tot,rank_ruled_out=bad,unresolved_by_rank=can,Qmin=qmin,Qmax=qmax,KEEP_BITS=KEEP_BITS)
print(res)
open('grid.json','w').write(json.dumps(res,indent=2)+'\n')
