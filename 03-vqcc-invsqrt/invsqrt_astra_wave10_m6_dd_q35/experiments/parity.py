# SPDX-License-Identifier: Apache-2.0
"""Retain the involutive parity slot and add a linear form of the updated high limb."""
from window import *
from angles import scatter
def run(m,neg,rule,main,L,off2,f2,cb,shift,extra=0):
    D=Data(m,neg,rule,5,f2,off2);D.base['main']=main
    D.L=L;D.pre=0
    base=derive(m,L,1,cb)
    base['bias']+=shift
    if extra:base['terms'][abs(extra)]=base['terms'].get(abs(extra),0)+(1 if extra>0 else -1)
    H=values(base).astype(np.int32)
    b=27-m-L
    t=2*D.p+H[(D.p>>(L-1))+len(H)//2]
    q=((t>>L)&((1<<b)-1))+(1<<b)
    if np.max(t)>=(1<<(26-m)):return
    best=-1e30
    w1,w0=D.w.copy(),D.w.copy()
    for c in (45,54,57):
        D.c=c
        if D.stage(H):continue
        v=fit(D.w,D.target,D.tol,threshold=-10**10)
        if v>best:best=v;code=c;seed=fit.delta;w0[:]=D.w
    if best< -350000000:return
    D.c=code+(1<<29)
    if D.stage(H):return
    w1[:]=D.w
    v=fit(w1,D.target,D.tol,threshold=-10**10)
    if v>best:best=v;seed=fit.delta
    seen={0,1<<b}
    print('run',m,neg,rule,main,L,f2,cb,shift,code,best,flush=True)
    def score(w):
        e=((w.astype(np.uint64)<<28)-D.target).view(np.int64)
        return D.tol-abs(e+scatter(w,seed))
    def save(mask,v):
        row=dict(D.base,L=L,pre=0,code=[0]+[(code>>(2*i))&3 for i in range(3)],cb=cb,off=shift,parity=mask,extra=extra,margin=v)
        with open('tmp/parities%d.ndjson'%m,'a') as f:f.write(json.dumps(row)+'\n')
        print('SUCCESS',row,flush=True)
    if v>0:save(1<<b,v)
    for it in range(3):
        q0=score(w0);q1=score(w1)
        ix=np.argpartition(np.minimum(q0,q1),500)[:500]
        ix=ix[q0[ix]!=q1[ix]]
        ax=q[ix]
        rank=[]
        for i in range(0,2<<b,1024):
            masks=np.arange(i,i+1024,dtype=np.uint32)
            sel=np.bitwise_count(masks[:,None]&ax.astype(np.uint32))&1
            r=np.where(sel==1,q1[ix],q0[ix])
            loss=np.maximum(0,20000000-r).sum(axis=1)-r.min(axis=1)
            rank.extend(zip(loss.tolist(),masks.tolist()))
        tries=0;start=best
        for loss,mask in sorted(rank):
            if mask in seen:continue
            seen.add(mask)
            D.c=code+((mask&((1<<b)-1))<<6)+((mask>>b)<<29)
            assert not D.stage(H)
            v=fit(D.w,D.target,D.tol,threshold=best)
            if v>best:
                print('better',mask,v,flush=True)
                best=v;seed=fit.delta
                if v>0:save(mask,v)
            tries+=1
            if tries>=6 or best>40000000:break
        if best==start or best>40000000:break
if __name__=='__main__':
    m=int(sys.argv[1])
    if m==7:
        for j in [(1,0,9,7,0,1,6,0),(1,0,9,8,0,1,6,-3),(0,9,9,8,0,2,6,4),(1,0,9,8,0,1,6,-4),(0,9,9,7,0,2,6,3),(1,0,9,7,0,1,6,1),(0,0,9,8,0,1,6,3),(0,9,9,8,0,1,6,4),(1,0,9,8,0,2,6,-3)]:run(m,*j)
    else:
        for j in [(0,0,9,7,0,2,8,6,-1),(1,0,9,7,0,2,8,-1),(1,0,9,7,0,2,8,1),(0,0,9,7,0,2,8,6),(0,9,9,8,0,2,8,4)]:run(m,*j)
