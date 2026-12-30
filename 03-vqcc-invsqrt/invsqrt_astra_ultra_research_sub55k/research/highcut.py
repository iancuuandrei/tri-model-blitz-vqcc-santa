# SPDX-License-Identifier: Apache-2.0
"""Degree probes for a wider inverse MAIN carry bank using the actual post-t12 word."""
from cube_base import make as cube_table
from lift_phase import test,pack
from words import *
from collections import Counter
import itertools
def cut():
    t=cube_table(6)
    hist=np.zeros(32768,bool)
    for x in chunks(65536):
        y=t[x-1];hist[((y['q'].astype(I)&127)<<8)|((y['U'].astype(I)>>12)&255)]=True
    a=np.flatnonzero(hist)
    q=128+(a>>8);u=M._wrap(a&255,8)
    d=q*2+1;V=(1<<15)+u
    h=V//(2*d);r=V-(2*h+1)*d
    y0=(r>=0).astype(I)
    assert np.all((r>=-512)&(r<512))
    Y,_=main(q,u<<12)
    assert np.all((Y>>19)==2*h+y0)
    return q,u,h,r
def func(v,c=7):return [(v>>j)&1 for j in range(c)]
def detect(q,r,h,depth=3):
    sig=(r>=0).astype(I);v=q&127
    ctrl=np.unique(v|(sig<<7)|((h&3)<<8))
    assert len(set((ctrl&255).tolist()))==len(ctrl)
    old=json.loads((BASE/'receipts/sign_slices.json').read_text())['care']
    assert [list(p)for p in zip((ctrl[np.argsort(ctrl&255)]&255).tolist(),(ctrl[np.argsort(ctrl&255)]>>8).tolist())]==old
    ans=[]
    for b in range(1,11):
        t=((r&1023)>>(10-b))
        idx,where=np.unique(t<<7|v,return_index=True)
        vv=func(idx,7+b);tar=[(h[where]>>j)&1 for j in (0,1)]
        T=test(vv,tar+[tar[0]^tar[1]],depth)
        print(b,len(idx),{j:z[0]for j,z in T.items()},flush=True)
        ans.append(dict(b=b,count=len(idx),degree={j:z[0] for j,z in T.items()}))
    return ans
def lowdim(q,u,h,r):
    # All pairwise projections of the upper remainder. A projection must be
    # distinct on rows with two contrary values, even after conditioning on q.
    v=q&127
    unique=np.unique(v|((r&1023)<<7)|((h&1)<<17))
    dset=set()
    for i in range(128):
        b=unique[(unique&127)==i]
        l=(b[b>>17==1]>>7)&1023;d=(b[b>>17==0]>>7)&1023
        dset.update(np.unique(l[:,None]^d[None,:]).tolist())
    W=np.array(sorted(dset),I)
    E=(np.bitwise_count(W[None,:]&np.arange(1024)[:,None])&1)
    ids=[u for u in range(1,1024)if E[u].all()]
    print('conflict differences',len(W),'parities',ids,flush=True)
    mask=np.flatnonzero(np.max(E,axis=1)>0)
    a0=[];ny=0
    for i in mask:
        U0=E[i]
        # independent accepted pairs not already solving this with one parity
        hit=np.flatnonzero(E[:,U0==0].all(axis=1))
        for j in hit:
            if min(i,j,i^j)<i or j>=i^j or i==j:continue
            if (i^j)in ids or i in ids or j in ids:continue
            a0.append((int(i),int(j)))
    print('alternative independent 2D projections',len(a0),a0[:6])
    return dict(differences=len(W),single=ids,pairs=len(a0),examples=a0[:10])
if __name__=='__main__':
    q,u,h,r=cut();L=detect(q,r,h,4);a=lowdim(q,u,h,r)
    write('highcut',dict(coverage=N,distinct=len(r),fits=L,project=a))
