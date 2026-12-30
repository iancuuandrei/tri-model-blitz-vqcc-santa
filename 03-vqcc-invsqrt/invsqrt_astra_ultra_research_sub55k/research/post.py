# SPDX-License-Identifier: Apache-2.0
"""Retarget the unchanged rank-(1,3) scale decoder to a changed arithmetic word."""
from words import *
from prefix import solve
from scale import _solve_post_q2, _fi_from_masks, cols, projection, factors
import random
def pack(v):
    return int.from_bytes(np.packbits(v,bitorder='little'),'little')
def xor(X,m):
    r=0
    while m:
        b=m&-m;r^=X[b.bit_length()-1];m^=b
    return r
def deps(X,m):
    out=[]
    B={}
    for i,c in enumerate(X):
        v=c&m;r=1<<i
        while v:
            j=v.bit_length()-1
            if j not in B:B[j]=v,r;break
            x,d=B[j];v^=x;r^=d
        if not v:out.append(r)
    return out
def make_post(q,y,r,seed=62660,tries=4200,log=False):
    bits=cols(y,25)+cols(q-128,3)+cols(r,2)
    n=len(bits)
    assert len(y)==255 and n==30
    X=[(1<<255)-1]+[pack(k) for k in bits]
    target=(1<<63)-1
    tgt=(np.arange(255)<63).astype(I)
    rng=random.Random(seed);one=X[0]
    best=[]
    for i in range(tries):
        A=rng.getrandbits(n+1);T=xor(X,A)
        sub=[T^one,T]
        # Every nonconstant leaf annihilates its own positive rows.
        vars0,vars1=(deps(X,t&target) for t in sub)
        def pick(t,L):
            pool=[xor(L,1<<j) for j in range(len(L))]+[0]
            if len(L)>1:pool.extend(xor(L,rng.getrandbits(len(L))) for _ in range(4))
            return min((((one^xor(X,u))&t).bit_count(),u) for u in pool)
        a,u=pick(sub[0],vars0);b,v=pick(sub[1],vars1)
        if u==v or a+b>=150:continue
        best.append((a+b,(1^u,A,u^v)))
    if len(best)==0 or min(best)[0]>131:
        import subprocess
        f=BASE/'scratch/post_x.bin';g=BASE/'scratch/post_hit.txt'
        f.write_bytes(b''.join(int(v).to_bytes(32,'little') for v in X))
        subprocess.run([str(BASE/'scratch/post.exe'),str(f),str(g),'2100000'],check=True)
        for line in g.read_text().splitlines():
            p=tuple(map(int,line.split()))
            best.append((p[0],p[1:]))
    if log:print('low supports',len(best),sorted(best)[:3],flush=True)
    for sz,w in sorted(best)[:30]:
        if sz>137:break
        L0,A,B=w
        act=xor(X,L0)^(xor(X,A)&xor(X,B))
        assert act.bit_count()==sz and act&target==target
        sub=[v&act for v in X]
        tool=BASE/'scratch/post2.exe'
        if tool.exists():
            import subprocess
            f=BASE/'scratch/post2cols.bin'
            idx=[i for i in range(255) if act>>i&1]
            def compress(r):
                return sum(((r>>k)&1)<<i for i,k in enumerate(idx)).to_bytes(24,'little')
            assert idx[:63]==list(range(63))
            f.write_bytes(b''.join(compress(r) for r in sub))
            out=subprocess.check_output([str(tool),str(f),str(seed),str(1<<min(20,max(8,sz-114)))],text=True).split()
            if out[0]=='none':continue
            j,*vals=map(int,out)
            if len(vals)==4:assert vals.pop()<500000000
            mask=tuple(vals)
            p=_fi_from_masks(n,w)
            z=_solve_post_q2(bits,p[1],tgt,mask)
            if len(factors(z[1])[1])>3:continue
            assert np.array_equal(projection(bits,p)&projection(bits,z),tgt)
            if log:print('found packed',sz,j,w,mask,flush=True)
            return w,mask,sz,j
        for j in range(1<<min(20,max(8,sz-114))):
            mask=tuple(rng.getrandbits(n+1) for _ in range(3))
            val=[xor(sub,t) for t in mask]
            sol=solve(sub+[k&v for k in val for v in sub[1:]],target)
            if sol is not None:
                p=_fi_from_masks(n,w)
                z=_solve_post_q2(bits,p[1],tgt,mask)
                if len(factors(z[1])[1])>3:continue
                assert np.array_equal(projection(bits,p)&projection(bits,z),tgt)
                if log:print('found',sz,j,w,mask,flush=True)
                return w,mask,sz,j
    raise ValueError('no post rank (1,3) mask')
def post_case(key,params):
    from fused import table
    w=get()[:255];q=w['q'].astype(I)
    u=table(w['D'].astype(I),q*2+1,*params)[0]
    y,r=main(q,u)
    a=make_post(q,y,r,log=True)
    write(key,dict(post=a))
if __name__=='__main__':post_case('post_feedback',(10,1,1,2))
