# SPDX-License-Identifier: Apache-2.0
"""Exact original-input #76 word port and scalar half-degree analysis.
No samples or degree information cross into a gate schedule.
"""
from pathlib import Path
import numpy as np
from collections import Counter
import json,sys,hashlib,importlib.util
from functools import cache
ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT.parent
def old(i):return LAB/('free_width_arch_%02d'%i)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lib(name,p,pin):
    assert digest(p)==pin
    sp=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
P=lib('bridge76',old(30)/'neon_bridge/check.py','1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d')
F=lib('field76',old(29)/'max_frontier/check.py','b74db623ede1fbb38922a9f3fea2d64379abed95c41cca13ed83a308403e414b')
mul,sq,rt,iv,eq,zeros=F.mul,F.SQ,F.ROOT,F.INV,F.equal,F.zero
def canon(a):return np.ascontiguousarray(a,dtype='<u2').tobytes()
def sha(a):return hashlib.sha256(canon(a)).hexdigest()
def save(tag,ver,proj=None):
    if '--fast' in sys.argv:return
    q=ROOT/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=ver,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,**(proj or {})))
    b=json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)
    if '--replay' in sys.argv:assert read(q)==json.loads(b)
    else:q.write_text(b+'\n',encoding='utf8')
    print('VERIFIED',tag,digest(q),flush=True)
def chunks(fast=False):
    arr=np.load(old(6)/'tmp/tape.npy',mmap_mode='r',allow_pickle=False)
    assert arr.shape==(103078,141) and arr.dtype==np.uint16
    for name,x in [('historical',arr[102400:102414,:70]),('directed',arr[102414:,:70]),('weighted',arr[:1024 if fast else 102400,:70])]:
        for i in range(0,len(x),2048):
            yield name,i,x[i:i+2048]
def prod(a,b,n=None):
    l=len(a)+len(b)-1 if n is None else n
    if len(a)>len(b):a,b=b,a
    z=zeros(l,max(a.shape[-1],b.shape[-1]))
    for i in range(min(l,len(a))):
        k=min(l-i,len(b))
        z[i:i+k]^=mul(b[:k],a[i])
    return z
def divide(a,b,l):
    # truncation to l terms, low order first. Invertible diagonal.
    assert b[0].all()
    z=zeros(l,a.shape[-1]);z[:min(len(a),l)]=a[:l];p=iv[b[0]]
    for j in range(l):
        z[j]=mul(z[j],p)
        n=min(len(b),l-j)
        z[j+1:j+n]^=mul(z[j],b[1:n])
    return z
def rem(a,b):
    # ascending coefficients. Return the exact remainder and quotient.
    c=a.copy();q=zeros(max(0,len(a)-len(b)+1),a.shape[-1])
    h=iv[b[-1]];assert h.all()
    for i in range(len(q)-1,-1,-1):
        q[i]=mul(c[i+len(b)-1],h)
        c[i:i+len(b)]^=mul(b,q[i])
    assert not c[len(b)-1:].any()
    return c[:len(b)-1],q
def split(x):
    for k in np.unique(x):
        yield int(k),np.flatnonzero(x==k)
def kernel(a,c,J,stats,back=False):
    # a monic up to known nonzero scale, deg a=n, deg c<n.
    # Return n moments of (J/c mod a)/a for each RHS in parallel.
    n=len(c);assert n==len(a)-1==J.shape[1]
    if n==0:return J
    prior=np.where(c[::-1].any(0),np.argmax(c[::-1]!=0,axis=0)+1,n+1)
    out=np.zeros_like(J)
    for k,x in split(prior):
        assert k<=n,('nontrivial gcd',n,len(x))
        stats[n,k]+=len(x)
        d=n-k;b=c[:d+1,x];A=a[:,x];r,_=rem(A,b)
        assert len(r)==d
        if back:
            Y=J[:,:d,x];H=J[:,d:,x]
        else:
            L=[rem(u[:,x],b) for u in J]
            small=np.stack([z[0] for z in L])
            f=np.stack([z[1] for z in L])
            Y=kernel(b,r,small,stats)
        # Laurent expansion. Continue the lower solution by k samples.
        # The correction from f is f_rev / a_rev on those high slots.
        ext=np.stack([divide(prod(y,b[::-1],n)[d:],b[::-1],k) for y in Y])
        if not back:
            H=ext^np.stack([divide(z[::-1],A[::-1],k) for z in f])
            out[:,:,x]=np.concatenate([Y,H],axis=1)
        else:
            f=np.stack([prod(z,A[::-1],k)[::-1] for z in H^ext])
            small=kernel(b,r,Y,stats,True)
            w=np.stack([prod(z,b) for z in f]);w[:,:d]^=small
            out[:,:,x]=w
    return out
def prepare(d,p):
    A=rt[d[::2]];B=rt[d[1::2]]
    U=rt[p[::2]];V=rt[p[1::2]]
    assert B[17].all()
    T=mul(U[17],iv[B[17]])
    top=mul(A[17],iv[B[17]])
    J=np.stack([U[:17]^mul(T,B[:17]),V])
    return A,B,A[:17]^mul(top,B[:17]),T,J
def weave(A,B,T,Y,back=False):
    # R9 interleaving. The missing tail of the even branch is excluded.
    l=zeros(35,len(T))
    c=zeros(34,len(T));c[::2]=B[1:][::-1];c[1::2]=A[1:][::-1]
    if back:
        l[:34]=divide(rt[Y[1:][::-1]],c,34)
        t=rt[Y[0]]^np.bitwise_xor.reduce(mul(A[1:],l[1:34:2]),axis=0)
        return t,np.stack([l[1:34:2],l[:34:2]])
    l[:34:2],l[1:34:2]=Y[1],Y[0]
    z=prod(c,l[:34],34)
    x=T^np.bitwise_xor.reduce(mul(A[1:],Y[0]),axis=0)
    return sq[np.vstack((x,z[::-1]))]
def solve(D,N,stats):
    A,B,C,T,J=prepare(D,N)
    Y=kernel(B,C,J,stats)
    K=weave(A,B,T,Y)
    # Independent check on all 35 coefficients, with no division by A or B.
    Dprime=zeros(35,D.shape[1]);Dprime[::2]=D[1::2]
    restored,_=rem(prod(Dprime,K),D)
    eq(restored,N)
    # Only D and K supplied to the reverse map.
    t,y=weave(A,B,np.zeros_like(T),K,True)
    eq(t,T);eq(Y,y)
    invstats=Counter()
    w=kernel(B,C,y,invstats,True)
    eq(w,J)
    z=np.empty_like(N)
    z[::2]=sq[np.vstack((w[0],np.zeros_like(t)))^mul(t,B)]
    z[1::2]=sq[w[1]]
    eq(z,N)
    return K,Y,t
def main():
    fast='--fast' in sys.argv
    out={};hh={};ct={}
    for name,i,x in chunks(fast):
        if name not in out:
            out[name]=dict(rows=0,passed_S1_S2=0,failures={},examples=[],scalar_jump_rows=0)
            hh[name]={s:hashlib.sha256() for s in ('raw','D','N','K','y')};ct[name]=Counter()
        q=out[name];q['rows']+=len(x)
        hh[name]['raw'].update(canon(x))
        errors,d,p,_,_=P.run_76_batch(x.T.astype(np.int32))
        for j,s in enumerate(errors):
            if s:q['failures'][s]=q['failures'].get(s,0)+1
        keep=np.flatnonzero([not s for s in errors])
        if len(keep):
            d=d[:,keep];p=p[:,keep]
            assert not P.verify_congruence_batch(x[keep].T.astype(np.int32),d,p,P.build_76_tables()['U'])
            d,p=d.astype(F.Z),p.astype(F.Z)
            q['passed_S1_S2']+=len(keep)
            K,Y,T=solve(d,p,ct[name])
            for s,y in [('D',d.T),('N',p.T),('K',K.T),('y',Y.reshape(34,-1).T)]:
                hh[name][s].update(canon(y))
            A,B,C,_,_=prepare(d,p)
            A=B;B=C
            live=np.ones(len(keep),bool)
            for k in range(17,0,-1):
                miss=live&(B[-1]==0)
                for i0 in np.flatnonzero(miss)[:1]:
                    if len(q['examples'])<12:q['examples'].append([i+int(keep[i0]),k])
                q['scalar_jump_rows']+=int(miss.sum())
                live&=~miss
                if k==1:break
                B[-1,~live]=1
                A,B=B,rem(A,B)[0]
        if i%20480==0:print('VERIFIED',name,i,q['passed_S1_S2'],q['scalar_jump_rows'],flush=True)
    for name,q in out.items():
        q['digests']={k:h.hexdigest() for k,h in hh[name].items()}
        q['jumps']={f'{a}/{b}':v for (a,b),v in sorted(ct[name].items())}
        q['by_degree']=dict(sorted(Counter({k:sum(v for (_,j),v in ct[name].items() if j==k) for k in range(1,18)}).items()))
        assert sum(k*v for k,v in q['by_degree'].items())==17*q['passed_S1_S2']
        print('VERIFIED domain',name,q['rows'],q['passed_S1_S2'],q['failures'],q['by_degree'],flush=True)
    if not fast:
        assert out['weighted']['rows']==out['weighted']['passed_S1_S2']==102400
        assert out['weighted']['digests']['raw']==read(old(30)/'receipts/linked30.json')['VERIFIED']['physical']['raw_sha']
    save('front',dict(groups=out,order=list(map(int,P.build_76_tables()['order'])),
        source='original #76 orientation, degree-17 Bezoutian, K=N/Dprime, no scan weighting yet',
        failed_scalar_values=0,failed_scalar_return=0),
        dict(scope='Word-level identity, actual width and HMR not inferred. Prior-stage failures reported separately.'))
if __name__=='__main__':main()
