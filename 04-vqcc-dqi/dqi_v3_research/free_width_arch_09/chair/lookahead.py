# SPDX-License-Identifier: Apache-2.0
"""Normalized two-sided correlation recursion with reversible odd look-ahead.
All cuts are derived inside the data. The independent canonical locator
is used only to compare a terminal fingerprint. No competition emitter.
"""
from mirror70 import *
from collections import Counter
def at(p,r,i):
    # g_{n+1+i}. All indices on the right half of the Toeplitz matrix.
    n=len(p)-1
    return plus1(mul(p,r[n+1+i:i:-1]),0)
def neg(p,r,i):
    return plus1(mul(p,r[i:i+len(p)]),0)
def sym(p):
    z=np.vstack((p,np.zeros_like(p[:1])))
    return z^z[::-1]
def leap(p,h):
    ell=len(h)-1
    if not ell:return reflect(p,h[0])
    V=sym(p)
    H=np.vstack((h,h[:-1][::-1]))
    x=prod(H,V)
    x[ell:ell+len(p)]^=p
    return x
def undo(q,ell):
    # The first nonzero pair sum gives ell. q has 2ell+1 extra positions.
    if not ell:
        p,t=reverse(q)
        return p,t[None,:]
    diff=q^q[::-1]
    assert not diff[:ell].any() and diff[ell].all()
    V=diff[ell:len(q)-ell]
    lhs=q[:ell+1].copy();lhs[-1]^=V[0]
    h=ag.solve(lhs,V,ell+1)
    assert h[0].all()
    t=q^prod(np.vstack((h,h[:-1][::-1])),V)
    assert not t[:ell].any() and not t[-ell-1:].any()
    p=t[ell:-ell-1];eq(V,sym(p))
    return p,h
def write(t,idx,n,h):
    ell=len(h)-1
    if ell:
        t[n:n+ell,idx]=1
        t[n+ell:n+2*ell+1,idx]=h
        t[n+ell,idx]^=1
    else:t[n,idx]=h[0]
    assert not (t[n+ell,idx]==1).any()
def forward_tape(S,stats):
    r=correlations(S);N=S.shape[1];tape=np.ones((70,N),np.int32)
    pos=np.zeros(N,np.int32);out=blank(71,N);out[0]=1
    singular=np.zeros(N,bool)
    for n in range(70):
        ids=np.flatnonzero(pos==n)
        if not len(ids):continue
        p=out[:n+1,ids]
        assert p[0].all() and (plus1(p,0)==1).all()
        w=r[:,ids]
        g=at(p,w,0)
        sigma=I[p[0]]
        v=g^sigma
        hit=v!=0
        if hit.any():
            u=ids[hit];a=mul(g[hit],I[v[hit]])
            h=a[None,:]
            write(tape,u,n,h)
            out[:n+2,u]=leap(p[:,hit],h)
            pos[u]=n+1;stats['block_1']+=len(u)
        ids=ids[~hit]
        max_d=(69-n)//2
        for ell in range(1,max_d+1):
            if not len(ids):break
            p=out[:n+1,ids];w=r[:,ids]
            v=at(p,w,ell)^neg(p,w,ell)
            hit=v!=0
            if not hit.any():continue
            u=ids[hit];p=p[:,hit];w=w[:,hit]
            de=v[hit];inv=I[de]
            cross=[de]
            h=blank(ell+1,len(u))
            for j in range(ell+1):
                if j:cross.append(at(p,w,ell+j)^neg(p,w,ell+j))
                val=at(p,w,j)
                for i in range(j):val^=mul(h[i],cross[j-i])
                h[j]=mul(inv,val)
            size=2*ell+1
            q=leap(p,h)
            assert q[0].all() and h[0].all() and (plus1(q,0)==1).all()
            write(tape,u,n,h)
            out[:n+size+1,u]=q
            pos[u]=n+size
            stats['block_'+str(size)]+=len(u)
            singular[u]=True
            ids=ids[~hit]
        if len(ids):
            # Leave a suffix of ones, which is not an admissible complete block.
            stats['terminal_'+str(n)]+=len(ids)
    assert not (pos&1).any()
    stats['rows']+=N;stats['handled_irregular']+=pop(singular)
    return tape,out,pos//2
def fill_next(p,r,j,want):
    # Right-hand moment at n+1+j has coefficient p[0].
    n=len(p)-1
    s=want.copy()
    if n:s^=plus1(mul(p[1:],r[n+j:j:-1]),0)
    r[n+1+j]=mul(s,I[p[0]])
def recover_moments(p,r,h):
    ell=len(h)-1
    if not ell:
        # h=t=d/(sigma+d). All valid t are different from one.
        fill_next(p,r,0,mul(h[0],I[mul(p[0],h[0]^1)]))
        return
    for i in range(ell):fill_next(p,r,i,neg(p,r,i))
    vs=[]
    for j in range(ell+1):
        a=at(p,r,j)
        for i in range(1,j+1):a^=mul(h[i],vs[j-i])
        vs.append(mul(a,I[h[0]]))
        fill_next(p,r,ell+j,vs[-1]^neg(p,r,ell+j))
def replay_tape(tape,restore):
    N=tape.shape[1]
    r=blank(71,N);r[0]=1;p=r.copy()
    pos=np.zeros(N,np.int32)
    ended=np.zeros(N,bool)
    for n in range(70):
        ids=np.flatnonzero((pos==n)&~ended)
        if not len(ids):continue
        displacement=first(tape[n:,ids]^1)
        for ell,ss in groups(displacement):
            u=ids[ss]
            x=p[:n+1,u]
            if ell==70-n:
                ended[u]=True
                if restore:
                    a=r[:,u]
                    for i in range(70-n):fill_next(x,a,i,neg(x,a,i))
                    r[:,u]=a
                continue
            assert n+2*ell<70
            h=tape[n+ell:n+2*ell+1,u].copy()
            if ell:h[0]^=1
            if restore:
                a=r[:,u]
                recover_moments(x,a,h);r[:,u]=a
            p[:n+2*ell+2,u]=leap(x,h)
            pos[u]+=2*ell+1
    assert not (pos&1).any()
    return p,pos//2,restore_moments(r) if restore else None
def extract_tape(p,m):
    N=p.shape[1];level=2*m.copy()
    t=np.ones((70,N),np.int32)
    a=p.copy()
    for b in range(70,0,-1):
        ix=np.flatnonzero(level==b)
        if not len(ix):continue
        q=a[:b+1,ix]
        for ell,ss in groups(first(q^q[::-1])):
            n=b-2*ell-1
            assert n>=0
            u=ix[ss]
            x,h=undo(q[:,ss],ell)
            a[:n+1,u]=x
            write(t,u,n,h)
            level[u]=n
    assert not level.any() and (a[0]==1).all()
    return t
def phi(A,v):
    # One involution in the locator ring, with weight X A'.
    m=len(v)
    if not m:return v
    return inv(A,rem(prod(sh(lift(A[1::2]),1),v),A))
def phase_boundary(p,degree_in):
    N=p.shape[1];g=blank(71,N);diag=blank(35,N)
    for m,ix in groups(degree_in):
        U,V=split(p[:2*m+1,ix],m)
        A=U.copy();A[:m]^=V
        assert A[-1].all() and (A[0]==1).all()
        g[:m+1,ix]=A
        g[36:36+m,ix]=phi(A,V)
        diag[:m,ix]=V
    # Return only the stored coefficient vectors. g[0] is the constant 1.
    return g
def from_phase(g):
    mvec=degree(g[:36]);p=np.zeros_like(g)
    for m,ix in groups(mvec):
        A=g[:m+1,ix];V=phi(A,g[36:36+m,ix])
        U=A.copy();U[:m]^=V
        for j in range(m+1):
            for i in laurent(j,m):
                p[i,ix]^=U[j]
                if j<m:p[i+1,ix]^=V[j]
    return p,mvec
def trial(s,stats):
    tape,p,weights=forward_tape(s,stats)
    y,k,_=replay_tape(tape,False)
    eq(y,p);eq(k,weights)
    out=phase_boundary(y,k)
    back,actual=from_phase(out)
    eq(back,p);eq(actual,weights)
    t=extract_tape(back,actual);eq(t,tape)
    rec,deg,orig=replay_tape(t,True)
    eq(rec,p);eq(deg,weights);eq(orig,s)
    return out,tape,weights
def main():
    check7();q='--fast' in sys.argv
    out={}
    for name in ('historical','directed','weighted'):
        src=data6()[COHORTS[name]]
        if q and name=='weighted':src=src[-360:]
        stats=Counter();hashes=Hs('normalized_terminal','tape','support')
        for pos,s in pieces(src,4096):
            frames,t,m=trial(s[:70],stats)
            for x,u in zip(hashes.values(),(frames,t,m)):x.update(canonical_bytes(u))
        h=hexes(hashes)
        if not q:
            old=read(R9/'receipts'/'mirror70.json')['VERIFIED']['cohorts'][name]
            assert h['normalized_terminal']==old['normalized_terminal']
            assert stats['handled_irregular']==old['stats']['stopped_before_support']
        print('VERIFIED',name,len(src),stats['handled_irregular'],{k:v for k,v in stats.items() if k.startswith('block_')},flush=True)
        out[name]=dict(rows=len(src),stats=dict(stats),hashes=h,failed=0)
    finish9('lookahead',dict(cohorts=out,
             scope='Complete logical bidirectional computation using true data, including all odd gaps and terminal.'),
           dict(gate_T=None,peak_Q=None,HMR=None,new_score=None,net_saving=None,build=False,
             missing=['reversible extraction of the tape','physical block alignment and nonunit updates','terminal inversion and scan','HMR and complete ledger']))
if __name__=='__main__':main()
