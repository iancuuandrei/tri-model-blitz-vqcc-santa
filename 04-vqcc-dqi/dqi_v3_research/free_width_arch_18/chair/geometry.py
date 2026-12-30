# SPDX-License-Identifier: Apache-2.0
"""All true-stop / exception histories for the fixed 17-clock polynomial model.
One algebraic witness per history, without any sampling or numerical search.
"""
from pathlib import Path
import sys
ROOT18=Path(__file__).resolve().parents[1]
R15=ROOT18.parent/'free_width_arch_15'
sys.path.insert(0,str(R15/'chair'))
from two_words import *
from math import comb
from placed import ext

def finish18(tag,v,extra=None):
    if '--fast' in sys.argv:return
    q=ROOT18/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=v,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,
        missing=extra or ['physical extraction from raw moments','coherent odd jumps in synthesis','full circuit, accounting and qualification']))
    if '--replay' in sys.argv:assert read(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',tag,digest(q),flush=True)

def tiles(n):
    if not n:
        yield ''
        return
    for p in tiles(n-1):yield '0'+p
    if n>=2:
        for p in tiles(n-2):yield '10'+p

def expand(p):
    # A run of adjacent dominoes represents a single rise and descent.
    out=''
    while p:
        if p[0]=='0':out+='.';p=p[1:];continue
        e=0
        while p.startswith('10'):p=p[2:];e+=1
        assert e
        out+='b'*e+'f'*e
    return out

def paths():
    # One extra flat step just before a genuine stop unless s=17.
    for s in range(18):
        for p in tiles(max(0,16-s)):
            core=expand(p)+('.' if 0<s<17 else '')
            yield s,core.ljust(16,'-'),p

def automatic(n,r=0,prior=False,stop=False):
    if n==0:
        if r==0 and (not stop or not prior):yield ''
        return
    if not prior and r+1<n:
        for tail in automatic(n-1,r+1,False,stop):yield 'b'+tail
    for tail in automatic(n-1,max(0,r-1),r>0,stop):yield ('f' if r else '.')+tail

def geometry():
    labels=list(paths());totals=Counter(s for s,_,_ in labels)
    for s in range(18):
        L=17-max(s,1)
        p={z for r,z,w in labels if r==s}
        machine={z.ljust(16,'-') for z in automatic(L,stop=bool(s))}
        assert p==machine and len(p)==totals[s]
        k=max(0,16-s)
        assert len(p)==sum(comb(k-i,i) for i in range(k//2+1))
    assert len(labels)==4181 and totals[0]==1597
    n=len(labels)
    stops=np.array([a for a,_,_ in labels],np.int32)
    act={k:np.array([w[17-k] for _,w,_ in labels]) for k in range(2,18)}
    # Terminal pair: (X,1) without a stop, (X^s,0) at a stop s.
    B=blank(18,n);C=blank(18,n)
    B[np.maximum(stops,1),np.arange(n)]=1
    C[0,stops==0]=1
    qmul=lambda x:nr.mp.Qmul(x)
    for k in range(2,18):
        b=act[k]=='b';f=act[k]=='f';flat=act[k]=='.'
        assert (b|f|flat==(stops<k)).all()
        def q(row):
            a=qmul(row);assert not a[18:].any();return a[:18]
        if b.any():C[:,b]=q(C[:,b])
        if f.any():B[:,f]=q(B[:,f])^C[:,f]
        if flat.any():
            acc=B[:,flat].copy()
            # At the first step above a true stop choose alpha=X.
            top=(stops[flat]==k-1)
            assert not acc[-1,top].any()
            acc[1:,top]=acc[:-1,top].copy();acc[0,top]=0
            c=B[:,flat].copy()
            B[:,flat]=q(C[:,flat])^acc;C[:,flat]=c
    assert (B[-1]==1).all() and not C[-1].any()
    # Independent downward pass from B,C alone. No prescribed event or
    # location is used to compute a control or a quotient.
    b,c=B.copy(),C.copy();r=np.zeros(n,np.int32);active=np.ones(n,bool)
    stop=np.zeros(n,np.int32);last=np.zeros(n,bool);height=0
    observed=[];overlap=0
    def deg(x):return np.where(x.any(axis=0),17-first(x[::-1]),-1)
    for k in range(17,0,-1):
        assert (deg(b)[active]==k+r[active]).all()
        assert (deg(c)[active]<=k-1-r[active]).all()
        cb=nr.mp.Qsplit(c);bb=nr.mp.Qsplit(b)
        hit=(~c.any(axis=0))&active
        special=(~cb[:2].any(0))&active&~hit
        assert bb[:2,active].any(0).all()
        assert not (last&(hit|special)).any()
        assert not (hit&(r>0)).any()
        stop[hit]=k;active&=~hit
        if k==1:assert not special.any() and not r.any();break
        rec=(r>0)&active&~special;regular=active&~special
        flat=regular&~rec
        tag=np.full(n,'-');tag[flat]='.';tag[rec]='f';tag[special]='b'
        eq(tag,act[k]);observed.append(tag)
        overlap+=int(last.sum())
        if special.any():
            c[:-2,special]=cb[2:,special];c[-2:,special]=0
        if regular.any():
            coeff=ext(nr.mp.reciprocal(cb[:2,regular]),bb[:2,regular])
            y=blank(19,len(coeff[0]))
            y[:-1]=b[:,regular]^mul(coeff[0],c[:,regular])
            y[1:]^=mul(coeff[1],c[:,regular])
            v=nr.mp.Qsplit(y);assert not v[:2].any()
            b[:-1,regular]=v[2:];b[-1,regular]=0
        b[:,flat],c[:,flat]=c[:,flat].copy(),b[:,flat].copy()
        r+=special.astype(np.int32)-rec.astype(np.int32)
        height=max(height,int(r.max()));last=rec
    eq(stops,stop);assert height==8
    return B,C,stops,dict(witnesses=n,without_stop=totals[0],all_terminal_counts=dict(totals),
         exact_maximum=height,verified_following_recovery=overlap,
         bit_count_schedule_only=(totals[0]-1).bit_length(),bit_count_with_stop=(n-1).bit_length(),
         source_sha=sha(np.vstack((B,C)).T.astype(np.uint16)),failures=0,
         scope='All paths in the polynomial model with exact common factor X^s. Split-locator realizability is not assumed.')

def directed():
    b,c,st,proof=geometry()
    n=len(st)
    rng=np.random.default_rng(20261230)
    a=c^mul(rng.integers(0,4096,size=n,dtype=np.int32),b)
    rhs=rng.integers(0,4096,size=(34,n),dtype=np.int32)
    for i in range(17):rhs[[i,i+17],:]=np.where((i<st)[None,:],0,rhs[[i,i+17],:])
    aa,bb,y,k,cost=nr.word_solve_ext(a,b,rhs,False)
    eq(aa,a);eq(bb,b);eq(k,st)
    u,v=nr.apply_pair(a,b,y[17:],y[:17]);eq(u,rhs[:17]);eq(v,rhs[17:])
    aa,bb,x,k,cost=nr.word_solve_ext(a,b,y,True)
    eq(x,rhs);eq(aa,a);eq(bb,b);eq(k,st)
    first_part=blank(36,n);first_part[::2]=a;first_part[1::2]=b
    pad=rng.integers(0,4096,size=(1,n),dtype=np.int32)
    def port(w):
        p=blank(34,n);p[::2]=w[:17];p[1::2]=w[17:]
        return np.vstack((first_part,p,pad)).T.astype(np.uint16)
    return port(rhs),port(y),proof
if __name__=='__main__':
    check7()
    x,y,r=directed()
    print('VERIFIED',r,flush=True)
    finish18('geometry',dict(trajectory=r,input_sha=sha(x),output_sha=sha(y),failed_restorations=0))
