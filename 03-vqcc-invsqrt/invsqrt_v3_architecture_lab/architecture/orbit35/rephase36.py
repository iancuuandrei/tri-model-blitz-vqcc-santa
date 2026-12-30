# SPDX-License-Identifier: Apache-2.0
"""m7 integer angle fitting on a physical signed basis, with no free phase."""
from pathlib import Path
import math,json,sys
ROOT=Path(__file__).resolve().parent
W=ROOT.parent/'council58'
sys.path.insert(0,str(W))
from round_search import cache,N,apply,columns,config,S,batches,objective,np,linprog
def signed_lp(w,e,t,mask,old,k=600):
    const=(1<<33)-mask
    sig=(mask>>np.arange(33,dtype=np.int64))&1
    m=t-np.abs(e+apply(w,old['delta'])+old['bias'])
    ix=np.argpartition(m,k)[:k]
    for step in range(18):
        A=((w[ix,None]>>np.arange(33))&1)-sig
        ub=np.r_[(t[ix]-e[ix])/S-const,(t[ix]+e[ix])/S+const]
        a=np.column_stack([np.r_[A,-A],np.ones(2*len(ix))])
        lp=linprog([0]*33+[-1],A_ub=a,b_ub=ub,bounds=(None,None),options=dict(threads=1))
        if not lp.success:return
        z=lp.x*S
        if z[-1]<3.866988e7:return
        d=np.rint(z[:-1]).astype(np.int64)
        bias=int(S*const-d@sig)
        margin=t-np.abs(e+apply(w,d)+bias)
        if margin.min()>=z[-1]-40:break
        ix=np.union1d(ix,np.argpartition(margin,110)[:110])
    return dict(margin=int(margin.min()),phase=objective(int(margin.min())),bias=bias,delta=d.tolist(),inv=mask,
        x=int(margin.argmin())+1,rows=len(w))
def batch():
    db=cache()
    base=config('root')
    ref,e=columns(db,0);tol=db['tol']
    slk=tol-np.abs(e+apply(ref,base['delta'])+base['bias'])
    assert slk.min()==38669880
    ids=np.union1d(np.argpartition(slk,13500)[:13500],np.arange(255))
    s=e[ids];u=ref[ids];t=tol[ids]
    print('full',len(slk),'active',len(ids),'threshold',slk[ids].max(),flush=True)
    best=38669880
    hits=[]
    for c in sorted(range(1,82),key=lambda j:abs(j-30)):
        mask=(1<<33)-c
        sol=signed_lp(u,s,t,mask,base,245)
        if not sol or sol['margin']<=best:continue
        row=signed_lp(ref,e,tol,mask,base)
        if row and row['margin']>best:
            best=row['margin']
            hits.append(row)
            print('change',c,best,row['phase'],flush=True)
            (ROOT/'angle36.json').write_text(json.dumps(row,indent=2))
    print('hits',len(hits),flush=True)
if __name__=='__main__':batch()
