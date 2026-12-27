# SPDX-License-Identifier: Apache-2.0
"""Family C. Dyadic segments and streaming affine phases without a stored coefficient register."""
from exact import *
from collections import Counter
import itertools
def ranges(p):
    x=1
    while x<=N:
        h=max(0,x.bit_length()-1-p)
        yield x,h
        x+=1<<h
def cost(n,h):
    # Reversible equality of n fixed high bits. A group computes its AND,
    # measures away the chain except the final flag, then restores the chain
    # to erase that flag after all phases for the segment.
    g=4
    lens=[n//g+int(i<n%g) for i in range(g)]
    lens.sort(reverse=True)
    wires=max([j+b-1 for j,b in enumerate(lens)]+[2*g-1+int(h>0)])
    return sum(b-1 for b in lens)+(g-1)+h,sum(max(0,b-2) for b in lens),22+wires
def solve(p=11):
    target,tol=reference()
    # x=1 has an unwrapped target of exactly one turn.
    best=1<<65
    hi=1<<65
    cnt=Counter()
    nseg=0
    worst=0
    worstx=None
    bad=0
    W=0
    active=None
    model=[]
    for x,h in ranges(p):
        nn=min(1<<h,N-x+1)
        nseg+=1
        sel=slice(x-1,x-1+nn)
        t=target[sel].view('i8')
        z=tol[sel]
        # Segments touching x<=4 are singletons, so t is safe as a signed representative.
        lo=t-z
        if nn==1:
            slope=0; a=int(t[0])
            m=int(z[0])
            if m<hi:hi=m;active=(x,nn,0)
        else:
            assert np.all(np.diff(lo,2)>=0)
            delta=int(lo[-1])-int(lo[0])
            dd=nn-1
            slope=(delta+dd//2)//dd
            steps=np.arange(nn,dtype='i8')
            baseline=steps*slope
            lower=int(np.max(lo-baseline))
            upper=int(np.min(t+z-baseline))
            a=(lower+upper)//2
            # The continuous optimum touches both lower endpoints and one upper row.
            vv=((t+z-int(lo[0]))*dd-steps*delta)
            j=int(np.argmin(vv))
            cap=int(vv[j])/(2*dd)
            if cap<hi:hi=cap;active=(x,nn,j)
            used=np.abs(a+baseline-t)
            bad+=int(np.sum(used>z))
            m=int((z-used).min())
            ratios=used/z
            if ratios.max()>worst:
                worst=float(ratios.max());worstx=x+int(np.argmax(ratios))
        best=min(best,m)
        emit=[a]+[slope<<i for i in range(h)]
        rotations,Ts=classes(emit)
        cnt['rotations']+=rotations;cnt['T']+=Ts
        F,R,Q=cost(22-h,h)
        W=max(W,Q)
        cnt['forward']+=F;cnt['undo']+=R
        model.append([x,h,a,slope])
    # LP sensitivity check on the three constraints certifying the worst block.
    x,nn,j=active; inds=np.array([0,nn-1,j])
    offs=x-1+inds
    t=target[offs].view('i8'); z=tol[offs]
    d=(t-t[0])/S
    A=np.column_stack([np.ones(3),inds])
    sol=linprog([0,0,-1],A_ub=np.column_stack([np.vstack([A,-A]),np.ones(6)]),
                b_ub=np.hstack([z/S+d,z/S-d]),bounds=(None,None))
    assert sol.success and abs(sol.x[-1]*S-hi)<5
    R=cnt['rotations']
    charge=(R*(.56*log2float(R,best)+5.3)+cnt['T'])/4 if best>0 else None
    return dict(p=p,N=N,segments=nseg,bad=bad,worst_x=worstx,worst_ratio=worst,margin=best,
                lp_upper_units=sol.x[-1]*S,active_block=active,Q=W,**cnt,charge=charge,
                score=W*(cnt['forward']+cnt['undo']+charge) if charge is not None else None),model
def log2float(R,m):return math.log2(R*(1<<64)/(math.pi*m))
if __name__=='__main__':
    combined=[]
    for p in (10,11):
        r,m=solve(p)
        print(json.dumps(r,indent=2),flush=True)
        combined.append(r)
        if p==11:np.save('stream.npy',np.array(m,dtype='i8'))
    Path('stream.json').write_text(json.dumps(combined,indent=2))
