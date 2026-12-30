# SPDX-License-Identifier: Apache-2.0
"""Odd-block Stieltjes fraction over the raw moment variable.
Two 70-word descriptions, no retained pivot tape at the phase boundary.
"""
from lookahead import *
def recip(u):
    r=np.zeros_like(u);r[0]=1
    assert u[0].all()
    return ag.solve(r,u,len(r))
def to_reflection(d):
    ell=len(d)-1
    t=d.copy()
    # H(z)=z^ell+sum_i d_i z^i (1+z)^(2ell-2i).
    for i in range(ell+1):
        for j in range(i):
            if (i-j)&~(2*ell-2*j)==0:t[i]^=d[j]
    t[-1]^=1
    return t
def get_tape(s,stats):
    x=s.copy();ncol=s.shape[1];off=np.zeros(ncol,np.int32)
    for n in range(70):
        idx=np.flatnonzero(off==n)
        if not len(idx):continue
        for ell,ss in groups(first(x[n:,idx])):
            ix=idx[ss]
            if ell==70-n:continue
            assert 2*ell+1<=70-n
            x[n+ell:,ix]=recip(x[n+ell:,ix])
            off[ix]+=2*ell+1
            stats['block_'+str(2*ell+1)]+=len(ix)
    assert not (off&1).any()
    return x
def wc(n):
    return n//2+1,(n+1)//2
def encode_rows(w,u):
    y=blank(71,w.shape[1])
    y[:len(w)]=w;y[36:36+len(u)]=u
    return y
def build(t):
    N=t.shape[1]
    y=blank(71,N);y[0]=1
    refl=np.ones_like(t)
    off=np.zeros(N,np.int32)
    for n in range(70):
        ids=np.flatnonzero(off==n)
        if not len(ids):continue
        a,b=wc(n)
        for ell,ss in groups(first(t[n:,ids])):
            ix=ids[ss]
            if ell==70-n:continue
            size=2*ell+1
            d=t[n+ell:n+size,ix]
            assert d[0].all() and len(d)==ell+1
            w=y[:a,ix];u=y[36:36+b,ix]
            assert w[0].all()
            new=plus(prod(d,w),sh(u,ell+1))
            right=sh(w,ell)
            assert (len(new),len(right))==wc(n+size)
            assert (new[-1]==1).all() if n%2 else (right[-1]==1).all()
            y[:,ix]=encode_rows(new,right)
            off[ix]+=size
            write(refl,ix,n,to_reflection(d))
    assert not (off&1).any()
    phase=blank(71,N)
    for m,ix in groups(off//2):
        A=y[:m+1,ix][::-1];V=y[36:36+m,ix][::-1]
        assert (A[0]==1).all() and A[-1].all()
        phase[:m+1,ix]=A;phase[36:36+m,ix]=phi(A,V)
    return phase,refl
def unbuild(output):
    N=output.shape[1]
    deg=degree(output[:36]);off=2*deg
    y=blank(71,N);tape=blank(70,N);rec=blank(70,N)
    for m,ix in groups(deg):
        A=output[:m+1,ix]
        assert (A[0]==1).all() and not output[36+m:,ix].any()
        v=phi(A,output[36:36+m,ix])
        y[:,ix]=encode_rows(A[::-1],v[::-1])
    for m in range(70,0,-1):
        ids=np.flatnonzero(off==m)
        if not len(ids):continue
        a,b=wc(m)
        for ell,ss in groups(first(y[36:36+b,ids])):
            ix=ids[ss];n=m-2*ell-1
            assert n>=0
            P=y[:a,ix];w=y[36+ell:36+b,ix]
            d=ag.solve(P,w,ell+1)
            assert w[0].all() and d[0].all()
            residual=plus(P,prod(w,d))
            assert not residual[:ell+1].any()
            u=residual[ell+1:]
            assert (len(w),len(u))==wc(n)
            y[:,ix]=encode_rows(w,u)
            tape[n+ell:m,ix]=d
            rec[n+ell:m,ix]=d
            rec[n+ell:,ix]=recip(rec[n+ell:,ix])
            off[ix]=n
    assert not off.any() and (y[0]==1).all() and not y[1:].any()
    return tape,rec
def main():
    check7();q='--fast' in sys.argv
    out={}
    for name in ('historical','directed','weighted'):
        src=data6()[COHORTS[name]]
        if q and name=='weighted':src=src[-256:]
        stats=Counter();hashes=Hs('normalized_terminal','tape','raw_quotients','moments')
        for pos,s in pieces(src,4096):
            t=get_tape(s[:70],stats)
            f,r=build(t)
            v,x=unbuild(f.copy())
            eq(v,t);eq(x,s[:70])
            if q:
                s2,y,m=forward_tape(s[:70],Counter());eq(r,s2)
                eq(f,phase_boundary(y,m))
            for z,val in zip(hashes.values(),(f,r,t,x)):z.update(canonical_bytes(val))
        h=hexes(hashes)
        if not q:
            old=read(R9/'receipts'/'lookahead.json')['VERIFIED']['cohorts'][name]
            for k in ('normalized_terminal','tape'):assert h[k]==old['hashes'][k]
            assert stats=={k:v for k,v in old['stats'].items() if k.startswith('block_')}
            assert h['moments']==rec8('jump2')['VERIFIED']['cohorts'][name]['hashes']['raw_S']
        print('VERIFIED',name,len(src),stats['block_1'],stats['block_3'],h['raw_quotients'],flush=True)
        out[name]=dict(rows=len(src),stats=dict(stats),hashes=h,failed=0)
    finish9('stieltjes',dict(cohorts=out,
              scope='Full reversible reference in the original moment variable. Each ordinary step exchanges one coefficient.'),
              dict(missing=['in-place extraction at low cost','coherent odd-block routing','weighted terminal and phase circuit'],
                gate_T=None,peak_Q=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
