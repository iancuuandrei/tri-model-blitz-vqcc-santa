# SPDX-License-Identifier: Apache-2.0
"""Bound all control masks by their unchanged words. Force linear constraints on otherwise free XORs."""
from u0 import *
from itertools import combinations
def controls(t):
    identical=(t['W0']==t['W1'])
    x=np.arange(N,dtype=np.int32)
    top=[]
    for j in ('s0','s1'):
        v=np.where(identical,t[j],np.int64(1<<58))
        top.extend(worst_rows(v,235).tolist())
    small=np.flatnonzero(identical[:255])
    return identical,np.unique(np.r_[top,small]).astype(I)
def coords(w,t,idx):
    x=idx+1;rt=refs()[idx]
    f=t[idx]
    return (f['W0'],f['W1'],f['bits'],err(w,f['W0'],x),err(w,f['W1'],x),rt[:,1].view(I))
def maskbits(bits,m):
    return (np.bitwise_count(bits & m)&1).astype(bool)
def constrain(rows):
    a={}
    for bits,sgn in rows:
        mask=(bits<<1)|sgn
        while mask>=2:
            index=mask.bit_length()
            if index not in a:
                a[index]=mask;break
            mask^=a[index]
        if mask==1:return -1,None
    domain=[]
    # Null vector basis of satisfying masks.
    for i in [0]+[1<<j for j in range(30) if j+2 not in a]:
        r=(i<<1)|1
        for j,c in sorted(a.items()):
            if (r&c).bit_count()%2:r^=1<<(j-1)
        domain.append(r>>1)
    if len(domain)>16:return len(a),None
    return len(a),[domain[0]^xor_others(domain,idx) for idx in range(1<<(len(domain)-1))]
def xor_others(domain,idx):
    v=0
    for j,k in enumerate(domain[1:]):
        if idx>>j&1:v^=k^domain[0]
    return v
def trial():
    w=get();t=tables();same,ids=controls(t)
    Z=np.flatnonzero((~same)&(t['s1']<110000000))
    Z=Z[np.argsort(t['s1'][Z])]
    W0,W1,B,E0,E1,T=coords(w,t,ids)
    y=W0;assert np.array_equal(y,W1)
    d=solve_lp(W0,E0,T,33,True)
    print('immutable',same.sum(),len(ids),d['bound'],d['upper'],flush=True)
    base=dict(immutable=int(same.sum()),subset=ids.tolist(),bound=d['bound'],dual=[[int(ids[i]+1),s,wt] for i,s,wt in d['dual']])
    W0,W1,B,E0,E1,T=coords(w,t,np.r_[ids,Z])
    g=len(ids)
    thr=61576747
    active=[];at=[];preds=[];candidates=[]
    for j in range(g,len(B)):
        # Test a flip, given earlier proven constraints and invariant rows.
        q=np.r_[np.arange(g),at].astype(I)
        v=np.r_[W0[q],W1[j]]
        raw=np.r_[E0[q],E1[j]]
        tt=np.r_[T[q],T[j]]
        upper=solve_lp(v,raw,tt,33)
        if upper['upper']<thr:
            a=solve_lp(v,raw,tt,33,True)
            if a['upper']>=thr:continue
            pp=[[int((at0 if i>=g else ids[i])+1),s,wt] for i,s,wt in []]
            active.append((int(B[j]),0));at.append(j)
            preds.append(dict(x=int(Z[j-g])+1,mask=int(B[j]),bound=a['bound'],dual=a['dual']))
        rankval,items=constrain(active)
        if (j-g)%50==0:print('at',j-g,'rank',rankval,len(at),flush=True)
        if rankval==30:break
    print('rank',rankval,'cases',None if items is None else len(items),flush=True)
    if items is not None:
        given=np.unique(np.r_[ids,np.flatnonzero(t['s0']<87000000),Z])
        W0,W1,B,E0,E1,T=coords(w,t,given)
        for mask in items:
            if not mask:continue
            c=maskbits(B,mask)
            a=solve_lp(np.where(c,W1,W0),np.where(c,E1,E0),T,33)
            if a['upper']<61576746:continue
            ww=np.where(maskbits(t['bits'],mask),t['W1'],t['W0'])
            ee=((ww<<28)+(w['oct'].astype(U)<<61)-refs()[:,0]).view(I)
            r=full_fit(ww,ee,refs()[:,1].view(I),33,given)
            print('full',mask,r['min_margin'],flush=True)
            candidates.append([mask,r])
            del ww,ee
    write('u0_forced',dict(base=base,threshold=thr,rank=rankval,predicates=preds,results=candidates))
if __name__=='__main__':trial()
