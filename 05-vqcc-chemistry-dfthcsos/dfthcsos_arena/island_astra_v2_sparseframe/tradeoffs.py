"""Compare factored XOR loaders for each allowed J, not a global synthesis bound."""
import math,json
import numpy as np
from pathlib import Path
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from mathframe import reference,N,pack,project,sample,decode,gram_error
from refinal import price

def dnonlinear(n):return (1<<n)-1-n

def folded(bits,j,low):
    rows=3976
    height=(rows+(1<<low)-1)>>low
    high=(height-1).bit_length()
    ladder=(high+1)//2
    lane=((1<<low)-1)*(bits-1)*j
    temp=max(lane+ladder,lane+dnonlinear(low))
    fl=(high//2)
    if low:
        # Keep the low phase basis and stream the high half depth-first.
        temp=max(temp,dnonlinear(fl)+high-fl-1)
    peak=12+j*bits+temp
    tree=height-high-1
    phase=dnonlinear(fl)+dnonlinear(high-fl) if low else 0
    t=tree+lane+dnonlinear(low)+phase
    return dict(bits=bits,J=j,lanes=1<<low,batches=75//j,selection_Q=12,
                circuit_Q=peak,cap=peak<=128,
                tree_T=tree,tap_T=lane,selector_T=dnonlinear(low),phase_T=phase,T_angles=t*2*(75//j))

def compare(shape,eff,bits):
    out=[]
    for j in [1,3,5,15]:
        opts=[folded(bits,j,low) for low in range(5)]
        feasible=[a for a in opts if a['cap']]
        if not feasible:
            out.append(dict(bits=bits,J=j,cap=False,public_qubits=12+j*bits))
            continue
        best=min(feasible,key=lambda a:a['T_angles'])
        best.update(price(shape,eff,bits,j,best['T_angles']))
        out.append(best)
    return out

def make():
    records=json.loads(Path('quantized.json').read_text())
    res={}
    for m in records:
        res[str(m['bits'])]=compare((65,60,34),m['lambda_eff'],m['bits'])
    res['note']='Design counts for dense derivatives. Only a compiled and verified family certifies a score. The maximum for phase repair uses streaming on the second half.'
    t,_,_=reference()
    v=pack(np.eye(N))
    a=float(v@t@v); b=float(np.trace(t))
    # For rank(X) <= B, trace(X)^2 <= B ||X||^2. The exact witness
    # vv^T-BI has Frobenius norm sqrt(N^2 - 2BN + B^2 D).
    res['rank_witness']={str(k):max(0.,(a-k*b)/np.sqrt(N**2-2*k*N+k*k*len(v))) for k in range(1,17)}
    res['moments']=dict(trace=b,trace_direction=a)
    Path('tradeoffs.json').write_text(json.dumps(res,indent=2)+'\n')

if __name__=='__main__':make()
