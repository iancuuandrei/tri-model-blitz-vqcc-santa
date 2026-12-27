# SPDX-License-Identifier: Apache-2.0
"""Check an integer angle vector and derive a sparse rational upper bound on the same local chart.
Forensic verifier only. Does not fit angles or generate gate instructions.
"""
from pathlib import Path
from fractions import Fraction as F
import json,sys,math
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
from model import main
from curve import correction
from scale import CODE

def exact(cols,rhs):
    # Rational Gaussian elimination on the support of the numerical optimum.
    B=[[F(a) for a in row]+[F(b)] for row,b in zip(zip(*cols),rhs)]
    rank=0;piv=[]
    for j in range(len(cols)):
        k=next((k for k in range(rank,len(B)) if B[k][j]),None)
        if k is None:continue
        B[rank],B[k]=B[k],B[rank]
        t=B[rank][j]
        B[rank]=[b/t for b in B[rank]]
        for k,r in enumerate(B):
            if k!=rank and r[j]:
                B[k]=[b-r[j]*a for a,b in zip(B[rank],r)]
        piv.append(j);rank+=1
        if rank==len(B):break
    for row in B[rank:]:
        if row[-1]:return None
    sol=[F(0)]*len(cols)
    for k,j in enumerate(piv):sol[j]=B[k][-1]
    return sol

def dual(n,case):
    w=root/'work'
    if case=='dense':
        a=next(t for t in json.loads((w/'precision5.json').read_text()) if t['cut']==0 and t['bias']==3.)['result']
    else:a=json.loads((w/f'angles{n}.json').read_text())
    z=np.load(w/'front5.npz')
    q,p,k=[z[i] for i in ('q','p','k')]
    if case=='dense':
        # Re-evaluate the fifth-degree quantizer in exact dyadic units.
        scale=1<<25;den=256*scale**5
        def corr(i):
            num=(1<<27)*i**2*(96*scale**3+80*scale**2*i+70*scale*i**2+63*i**3)
            return (2*num+7*den)//(2*den)
        C=np.fromiter((corr(i) for i in range(-262144,262144)),dtype=np.int32)
        U=2*p+C[p+262144]
    else:
        U=2*p+correction()[(p>>7)+2048]
        if case=='encoded':U[:255]^=np.array(CODE,dtype=np.int32)[k[:255]-7]
    y,_=main(q,U);word=y.astype(np.int64)<<k
    del U,q,p,k,y
    z=np.load(w/'ref.npz');tol=z['tol'];target=z['target']
    ph=((word.astype(np.uint64)>>33)<<61)+np.uint64(1<<61)
    m=(~word>>(33-n))&((1<<n)-1)
    for j,b in enumerate(a['angles']):
        ph+=np.uint64(b%(1<<64))*((m>>j)&1).astype(np.uint64)
    e=(ph-target).view(np.int64)
    sl=tol-np.abs(e); s0=int(sl.min())
    r0=int(a['margin'])
    ids=sorted(np.flatnonzero(abs(sl-r0)<=64).tolist(),key=lambda i:(int(sl[i]),i))
    print(n,case,'min',s0,'ref',r0,'active',len(ids),flush=True)
    cols=[]
    def column(i):
        s=int(np.sign(e[i]));return [1]+[s*((int(m[i])>>j)&1) for j in range(n)]
    seen=set()
    ids=[i for i in ids if tuple(column(i)) not in seen and not seen.add(tuple(column(i)))]
    for i in ids:cols.append(column(i))
    rhs=[1]+[0]*n
    weights=exact(cols,rhs)
    if weights is None or min(weights)<0:
        print('no sparse certificate on this ordering',flush=True);return
    assert all(sum(x*y for x,y in zip(row,weights))==b for row,b in zip(zip(*cols),rhs))
    ub=sum(v*int(sl[i]) for i,v in zip(ids,weights))
    assert ub>=s0
    record=dict(controls=n,case=case,integer_margin=s0,upper_num=ub.numerator,upper_den=ub.denominator,
                upper_float=float(ub),guaranteed_infeasible_local_chart=ub<0,terms=[
                    dict(x=i+1,weight=str(r),sign=int(np.sign(e[i])),mask=int(m[i]),slack=int(sl[i]))
                    for i,r in zip(ids,weights) if r])
    print('upper',float(ub),'dual support',len(record['terms']),flush=True)
    (root/'analysis'/f'dual_{case}{n}.json').write_text(json.dumps(record,indent=2))
if __name__=='__main__':
    for n,stage in [(33,'encoded'),(32,'encoded'),(32,'baseline'),(32,'dense')]:dual(n,stage)

