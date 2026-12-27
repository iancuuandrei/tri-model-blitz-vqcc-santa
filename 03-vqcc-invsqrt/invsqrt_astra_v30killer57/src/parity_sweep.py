# SPDX-License-Identifier: Apache-2.0
"""Select a free affine low bit after lifting. No changes to the higher carry predicates."""
from coarse import *
from angles import solve
def scatter(w,angles):
    y=np.zeros(len(w),dtype=angles.dtype)
    for i in range(0,len(angles),11):
        a=angles[i:i+11]
        h=np.arange(1<<len(a))
        b=((h[:,None]>>np.arange(len(a)))&1)@a
        y+=b[(w>>i)&(len(h)-1)]
    return y
def sweep(t):
  out=[]
  for mask in [0,512,768,896,960]:
    assert not t.set(mask)
    w0=t.w.copy();p=t.p.copy();u=t.u.copy()
    assert not t.set(mask,parity=4096)
    w1=t.w.copy()
    feats=(((u>>8)&4095)|(((t.B.astype(np.int32)>>6)&127)<<12)|(1<<19)).astype(np.uint32)
    feats[:4]=((u[:4]>>8)&4095)|((t.q0[:4]&127)<<12)|(1<<19)
    for drop in (1,0):
        best=-1e18;tested=set();seed=np.array(WITNESS)-1
        for iteration in range(5):
            oldbest=best
            if iteration==0:tries=[0,1<<19]
            else:
                def slack(w):
                    w=w&~drop
                    return t.tol-np.abs(((w.astype(np.uint64)<<28)-t.tar).view(np.int64)+scatter(w,delta))
                s0,s1=slack(w0),slack(w1)
                z=np.minimum(s0,s1)
                ix=np.argpartition(z,500)[:500];ix=ix[s0[ix]!=s1[ix]];ix=ix[np.argsort(z[ix])[:192]]
                # Walsh correlations of the squared deficits rank all 2^20 masks.
                aim=max(40000000,int(best)+18000000)
                A=np.minimum(0,s0[ix]-aim).astype(float);B=np.minimum(0,s1[ix]-aim).astype(float)
                tab=np.zeros(1<<20)
                np.add.at(tab,feats[ix],A*A-B*B)
                for i in range(20):
                    z=tab.reshape(-1,2,1<<i)
                    a,b=z[:,0,:],z[:,1,:]
                    a[:],b[:]=a+b,a-b
                tries=[int(m) for m in np.argsort(tab)[:50] if int(m) not in tested][:5]
            for m in tries:
                tested.add(m)
                t.w=np.where(np.bitwise_count(feats&m)&1,w1,w0)
                t.error=((t.w.astype(np.uint64)<<28)-t.tar).view(np.int64)
                a,ix=t.lp(drop=drop,mask=0,seed=seed,stop=False)
                if a['margin']>best:
                    best=a['margin'];delta=np.array(a['delta']);seed=ix
                    item=dict(div_mask=mask,parity_mask=m,**brief(a));print(item,flush=True)
                    out.append(item)
                    (ROOT.parent/'receipts'/'parity_sweep.json').write_text(json.dumps(out,indent=2))
            if best<=oldbest or (drop and best>90000000):break
if __name__=='__main__':sweep(Trial())

