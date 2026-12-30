# SPDX-License-Identifier: Apache-2.0
"""Optimize the scaled square in coefficient space subject to all-x signed margins.
Compute exact post-division coverage by coarse cubic bin. Integer arithmetic."""
from dd_grid import *
def split(depth=14,off=0):
    def z(i):return (T<0).astype(I) if i==1 else (~T>>(12-i))&1
    W=np.full_like(T,4096);cols=[]
    for i in range(1,13):
        for j in range(i+1,13):
            if i+j<=depth:
                b=z(i)^z(j)
                if i+j==depth:cols.append(b)
                W-=b<<(14-i-j)
    return W,cols
def groups(clock):
    return (T+2048)>>(12-clock)
def score_base(h,grid,t,W,clock,method):
    G=groups(clock);n=1<<clock;r=1<<(12-clock)
    from fractions import Fraction
    w=(T+.5)*128/(1<<26)
    ideal=2**27*(2.5*w**3+4.375*w**4)
    center=ideal.reshape(n,r).mean(1)
    center=np.rint(center*(4/3)).astype(I)
    best=np.full(n,-(1<<62),I);choice=best.copy();nf=np.full(n,N+1,I)
    no=np.arange(len(T))
    for k in range(-19,15):
        C=(center+k)[G];A=W+C
        if method==0:y=2*((3*A+1)>>3)
        if method==1:y=6*(A>>3)
        if method==2:y=2*((3*(A>>2))>>1)
        if method==3:y=2*((3*(A>>1))>>2)
        if method==4:y=2*((3*(A>>2)+1)>>1)
        if method==5:y=2*(3*(A>>3)+(T&1))
        if method==6:y=2*(3*(A>>3)+((T>>11)&1))
        off=(y+(T&1)-h)
        valid=abs(off)<=12
        z=grid[no,12+np.clip(off,-12,12)]
        ok=np.where(valid,z['m'],-(1<<62)).reshape(n,r).min(axis=1)
        prob=np.where(valid,z['f'],N+1).reshape(n,r).sum(axis=1)
        new=(ok>best)|((ok==best)&(prob<nf))
        best[new]=ok[new];choice[new]=(center+k)[new];nf[new]=prob[new]
    return dict(method=method,clock=clock,margin=int(best.min()),bad_bins=int((best<0).sum()),loss=int(nf.sum()),
        coefficients=choice.tolist(),windows=best.tolist())
def run():
    data=[]
    for a,f in [(1,0),(0,1)]:
        h,d,r=table(a=a,tail5=f)
        for depth in (12,13,14):
            W,_=split(depth)
            for clock in (4,5,6,7,8):
                out=[]
                for method in range(7):
                    answer=score_base(h,d,r,W,clock,method)
                    data.append(dict(**answer,start=a,tail5=f,depth=depth))
                    out.append([answer['bad_bins'],answer['loss']])
                print(a,depth,clock,str(out),flush=True)
    write('dd64_shapes',dict(solutions=data,scope='x>=64, best of adjacent cubic bins given fixed angle basis, no omitted sample claimed as a win'))
if __name__=='__main__':run()
