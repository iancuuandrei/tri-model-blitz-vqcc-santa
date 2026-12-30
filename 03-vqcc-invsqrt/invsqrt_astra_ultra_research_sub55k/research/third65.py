# SPDX-License-Identifier: Apache-2.0
"""Screen joint simplification of quotient steps three and four."""
from mux4lp import *
def both(q,u,variant=0,mode=0):
    y,v=t5(q,u,2)
    d=q*2+1;ref=1^(y>>1&1)
    for j in range(3,8):
        s=(v<0).astype(I)
        a=(d>>(j-1))&1;b=(d>>(j-2))&1
        p=int(j==7);c=((d>>7)&1)if p else a
        if j==3:
            if variant==0:c=np.where(s==ref,b,a)
            if variant==1:c=1^((q^(q>>6))&1)
            if variant==2:c=b
            if variant==4:c=1^(b^((q>>5)&1))
            if variant==5:c=1-b
            if variant==6:c=1-a
            if variant==7:c=np.where(s==ref,a,b)
        if j==4:
            if mode==0:c=np.where(s==ref,b,a)
            if mode==2:c=b
            if mode==3:c=np.where(s==ref,a,b)
            if mode==4:c=np.where(s==(1^(y&1)),b,a)
            if mode==5:c=np.where(s==(1^(y>>1&1)),b,a)
        v=M._wrap(v-(1-2*s)*(((d>>(j+p))+c)<<p),10-j);y=y*2+(v>=0)
    return y,v
def cmp(h,i,j):
    q,k,u=(h[y].astype(I)for y in ('q','k','U'))
    return tuple(route(both(q,u^m,i,j)[0],k).astype(U) for m in (0,1))
def sweep():
    from mux65 import data
    t=cube_table(6);z=data()
    d=read('cube3_basis')['model']['fit']['mods']
    idx=np.unique(np.r_[np.arange(255),z['x']-1])
    h=t[idx];Y,TT=refs()[idx,0],refs()[idx,1].view(I)
    samples={}
    for i in [0,1,2,3,4,5,6,7]:
        for j in [0,1,2,3,5]:
            a,b=cmp(h,i,j)
            if i==0 and j==0:
                assert np.array_equal(a,h['W0']) and np.array_equal(b,h['W1'])
            e=((a<<28)+(h['oct'].astype(U)<<61)-Y).view(I)
            f=((b<<28)+(h['oct'].astype(U)<<61)-Y).view(I)
            v=TT-np.abs(e+subset_sum(a,d));w=TT-np.abs(f+subset_sum(b,d))
            same=np.flatnonzero(a==b)
            m=solve_lp(a[same],e[same],TT[same],33,True)
            val=v>w
            cs=solve_lp(np.where(val,a,b),np.where(val,e,f),TT,33)
            n=int(np.sum((v<0)&(w<0)))
            if m['upper']>-150000000 or i==1:
                print(i,j,'bad',n,'bound',round(m['upper']),'trial',round(cs['upper']),flush=True)
            samples[f'{i}_{j}']=dict(opt_misses=n,min_local=int(np.maximum(v,w).min()),bound=m['bound'],
              dual=[(int(idx[same[k]])+1,p,h)for k,p,h in m['dual']],chosen=float(cs['upper']))
    write('third65',dict(scope='subset at fixed octave shifts. Only upper bounds use the immutable rows.',rows=len(h),results=samples))
if __name__=='__main__':sweep()
