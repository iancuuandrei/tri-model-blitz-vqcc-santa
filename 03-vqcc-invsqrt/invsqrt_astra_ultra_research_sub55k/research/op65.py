# SPDX-License-Identifier: Apache-2.0
"""Train the exposed MAIN residual on rare scale classes. A single parity
can then replace a product in the terminal exponent decoder."""
from cube_base import make as cube_table
from bus import *
import itertools
from prefix import solve
from angle_lp import subset_sum
def read(k):return json.loads((BASE/f'receipts/{k}.json').read_text())
def run():
    t=cube_table(6);base=read('cube3_basis')['model']
    keys=[tuple(k) for k in read('bus_start')['columns']]
    a,b=domains(t,t,base['fit']['mods'])
    n=len(keys);mask=int(base['mask'],16)
    j=np.flatnonzero(np.minimum(a,b)<=70000000)
    print('critical',len(j),len(keys),flush=True)
    order=j[np.argsort(np.minimum(a[j],b[j]))]
    idx=np.unique(np.r_[j,np.arange(255)])
    B=boolmat(t,idx+1,keys);ystar=((B.astype(I)@np.array([mask>>j&1 for j in range(n)],I))&1)
    assert np.min(np.where(ystar,b[idx],a[idx]))==61689477
    q=t[:255]['q'].astype(I);k=t[:255]['k'].astype(I);u=t[:255]['U'].astype(I)
    y0,r0=main(q,u);y1,r1=main(q,u^1)
    X0=ysignals(q,y0,r0);X1=ysignals(q,y1,r1)
    print('low parity Y unchanged',sum((y0==y1)[:63]),'diff r0',sum(((r0^r1)&1)[:63]),'diff r1',sum((((r0^r1)>>1)&1)[:63]),flush=True)
    W=list(map(lambda w:int.from_bytes(w,'little'),np.packbits(B,axis=1,bitorder='little')))
    g=Lin(len(j))
    print('p9 rank fixed affine',len(X0[0]),flush=True)
    terms=[]
    for skip in [0,1,2,3,4,5,6,7,8,9,10,12,16,24,32,40,44,48,50,52,54,55,56,57,58,59,60,61,61.689477]:
        bound=round(skip*1000000)
        jj=np.flatnonzero(np.minimum(a[idx],b[idx])<bound)
        other=jj[idx[jj]>=63]
        have=Lin(len(jj),True)
        for i in other:have.add(W[i],i)
        small=[i for i in jj if idx[i]<63]
        allfix=len(jj)
        for i in small:have.add(W[i],i)
        rr=len(have.b)
        for i in range(63):have.add(W[i],i)
        additional=len(have.b)-rr
        if skip in (0,10,16,40,48,52,56,58,60,61,61.689477):print(skip,len(other),len(small),rr,additional,flush=True)
        terms.append(dict(target=bound,n_all=allfix,n_small=len(small),rank=rr,variable_low=additional))
    write('op65',dict(N=N,terms=terms))
def ysignals(q,y,r):
    return np.column_stack([np.ones(len(q),I)]+[(y>>j)&1 for j in range(25)]+[(q>>j)&1 for j in range(3)]+[(r>>j)&1 for j in range(2)])
if __name__=='__main__':run()
