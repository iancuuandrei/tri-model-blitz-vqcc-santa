# SPDX-License-Identifier: Apache-2.0
"""Explicit logical circuit synthesis and exact reachable-pair proof, Door A.
All non-Clifford writes use exact Toffoli. No adaptation except CZ by fresh X outcomes.
"""
from collections import Counter
import itertools, hashlib, random, gzip, json
from functools import lru_cache
import numpy as np

A=1473
def bits(x):
    while x:
        b=x&-x
        yield b.bit_length()-1
        x^=b
def bpack(x):return int.from_bytes(np.packbits(x,bitorder='little').tobytes(),'little')
def unpack(x,n):return np.unpackbits(np.frombuffer(x.to_bytes((n+7)//8,'little'),np.uint8),bitorder='little')[:n]
def xor(ls,m):
    r=0
    for i in bits(m):r^=ls[i]
    return r
def dots(data,mask):
    return sum(((mask&v).bit_count()&1)<<i for i,v in enumerate(data))
def add(S,v,c=0):
    while v:
        j=v.bit_length()-1
        if j not in S:
            S[j]=(v,c)
            return None
        a,b=S[j];v^=a;c^=b
    return c
def solve(S,v):
    c=0
    while v:
        j=v.bit_length()-1
        if j not in S:return None
        a,b=S[j];v^=a;c^=b
    return c
def rank(V):
    b={}
    for v in V:add(b,v)
    return len(b)
def mat(z):
    return ((z[:,:,None]>>np.arange(6,dtype='u1'))&1).reshape(len(z),-1)
def bits30(x):
    return (x.reshape(-1,5,6)@(1<<np.arange(6,dtype='u1')))
def ends(q,k):return (q[:,5*k-5:5*k] if k else np.zeros((len(q),5),'u1')),q[:,5*k:5*k+5]
def gauge(z):return (z>>6)^((z>>5)&1)
def asword(x,d):
    y=bits30(d)^x
    return (y&63)|(((y>>5&1)^gauge(x))<<6)
def wire(j):return 11+7*(j//6)+j%6 if j<30 else 17+7*(j-30)
def rowints(arr):return [bpack(x) for x in arr]
def mono(n,m):return bpack((np.arange(n)&m)==m)
def anf(v,n):
    for i in range(n):
        low=mono(1<<n,1<<i)
        v^=(v<<(1<<i))&low
    return v
def mixed_rank(D,M=16):
    z=D[:A-1].reshape(-1,M,D.shape[-1])
    y=z^z[:,:1]^z[:1]^z[0,0]
    return rank(rowints(y.reshape(-1,D.shape[-1]).T))
def mask_diagnostics(d,free):
    # For each output and each high bank, solve all observed low rows in
    # the specified ANF subspace. A left-null relation is an obstruction.
    p=[1,2,4,8,3,5,6,7,10,12,14,15,9,11,13]
    v=d[:-1].reshape(92,16,30)
    f=free[:-1].reshape(92,16,30)
    res={}
    for n in (6,8,12,15):
        coeff=[sum(((m&i)==m)<<j for j,m in enumerate([0]+p[:n])) for i in range(16)]
        errors=0
        for h in range(92):
            for j in range(30):
                S={}
                for l in range(16):
                    if not f[h,l,j] and add(S,coeff[l],int(v[h,l,j]))==1:
                        errors+=1;break
        res[n]=errors
    observed=(~f).sum((1,2))
    # Certify output-rank lower bounds from fully observed 2 x 2 differences.
    full=(~f).all(2)
    lo={}
    edges=[]
    for h in range(92):
        for i,j in itertools.combinations(np.flatnonzero(full[h]).tolist(),2):
            t=bpack(v[h,i]^v[h,j])
            if (i,j) in lo:edges.append(t^lo[i,j])
            else:lo[i,j]=t
    return dict(inconsistent_bank_columns_by_L=res,
        observed_by_bank=[int(observed.min()),float(observed.mean()),int(observed.max())],
        output_rank_lower=rank(edges),known_rectangles=len(edges),uncompleted_m=mixed_rank(d))

def partial_solve(vals,obs):
    """Minimum prefix of a fixed ordered dictionary, allowing shared pure-low offsets.
    A pivot p eliminates an observed equation as soon as the prefix includes p.
    All rows still left constrain exactly one common vector of 480 offsets.
    """
    pending=[];echelon=[]
    for h in range(92):
        S=[None]*480
        for j in bits(obs[h]):
            v=vals[j];tag=1<<j
            while v:
                i=(v&-v).bit_length()-1
                el=S[i]
                if el is None:
                    S[i]=(v,tag)
                    pending.append((i,tag,(tag&obs.values[h]).bit_count()&1))
                    break
                v^=el[0];tag^=el[1]
            assert v
        echelon.append(S)
    residual={}
    bound=30
    for pos,t,b in sorted(pending,key=lambda r:-r[0]):
        if pos<30:break
        if add(residual,t,b)==1:
            bound=pos+1
            break
    W=(bound-30+1)//2
    col=30+2*W
    xlo=0
    for i in sorted(residual):
        v,b=residual[i]
        if (v&xlo).bit_count()%2!=b:xlo|=1<<i
    solutions=[];out=[]
    for h,eqs in enumerate(echelon):
        v=obs.values[h]^xlo
        sol=0
        for i in range(col-1,-1,-1):
            row=eqs[i]
            if row is not None and (((row[0]&sol).bit_count()^(row[1]&v).bit_count())&1):
                sol|=1<<i
        r=dots(vals,sol)^xlo
        assert not (r^obs.values[h])&obs[h]
        solutions.append(sol);out.append(r)
    return W,xlo,solutions,out
class Observed(list):pass
# For each group the two independent nonlinear monomials share a low stage.
GROUPS=[(3,7),(5,13),(6,14),(9,11),(10,12),(7,15)]
@lru_cache(maxsize=12)
def basis16(seed,anchors=()):
    rng=random.Random(seed)
    tt=[mono(16,i) for i in range(16)]
    desc=[];cols=[];S={}
    def atom(u,t):return sum(u<<(30*i) for i in bits(t))
    for j in range(30):
        z=atom(1<<j,65535)
        assert add(S,z) is None
        cols.append(z)
    # Generic pairs span at most 2 bits per h. Enforce independence,
    # then finish the dictionary including single missing directions.
    groups=[]
    for g in range(6):groups.extend([g]*(38 if g<5 else 35))
    # Plant exact low ANF differences for the stiffest full banks. Each
    # consumes at most 15 writes. Their other halves and all coefficients
    # on unplanted banks remain solver variables.
    for z in anchors:
        cols0=[anf(sum(((z>>(30*l+j))&1)<<l for l in range(16)),4) for j in range(30)]
        for m in range(1,16):
            u=sum(((v>>m)&1)<<i for i,v in enumerate(cols0))
            if not u:continue
            g=rng.choice([g for g,pair in enumerate(GROUPS) if m in pair or m in (1,2,4,8)])
            a,b=GROUPS[g]
            p=1<<m
            c=atom(u,tt[m])
            if add(S,c) is not None:continue
            for _ in range(20):
                q=(1<<(a if m==b else b))^sum(1<<i for i in (1,2,4,8) if i!=m and rng.getrandbits(1))
                e=atom(u,xor(tt,q))
                if add(S,e) is None:break
            else:raise ValueError("insufficient partner")
            desc.append((g,p,q,u));cols.extend((c,e))
            if g in groups:groups.remove(g)
    rng.shuffle(groups)
    for it in range(225-len(desc)):
        for att in range(180):
            g=groups[it] if att<5 else rng.randrange(6)
            a,b=GROUPS[g]
            p=(1<<a)^sum(1<<i for i in (1,2,4,8) if rng.getrandbits(1))
            q=(1<<b)^sum(1<<i for i in (1,2,4,8) if rng.getrandbits(1))
            u=rng.randrange(1,1<<30)
            P,Q=xor(tt,p),xor(tt,q)
            c,e=atom(u,P),atom(u,Q)
            tmp=S.copy()
            if add(tmp,c) is None and add(tmp,e) is None:
                S=tmp;desc.append((g,p,q,u));cols.extend((c,e));break
        else:raise ValueError(('incomplete basis',it,len(S)))
    assert len(S)==480
    return [bpack(v) for v in np.array([unpack(z,480) for z in cols]).T],desc
def pair16(x,y,free,seed,plant=0):
    d=mat(x^y)
    obs=Observed(rowints((~free[:-1]).reshape(92,-1)))
    obs.values=rowints(d[:-1].reshape(92,-1))
    hard=sorted(range(92),key=lambda j:-obs[j].bit_count())
    anchors=tuple(obs.values[j]^obs.values[hard[0]] for j in hard[1:plant+1])
    vals,desc=basis16(seed,anchors)
    W,z,sol,out=partial_solve(vals,obs)
    completed=np.vstack((np.stack([unpack(v,480) for v in out]).reshape(-1,30),d[-1:]))
    assert not np.any((completed^d)&~free)
    low=[sum(((z>>(j+30*l))&1)<<l for l in range(16)) for j in range(30)]
    hi=[sum(((v>>j)&1)<<i for i,v in enumerate(sol))|((int(d[-1,j])^(low[j]&1))<<92) for j in range(30)]
    pairs=[]
    for i,(g,p,q,u) in enumerate(desc[:W]):
        F,G=[sum(((v>>j)&1)<<h for h,v in enumerate(sol)) for j in (30+2*i,31+2*i)]
        if not (F|G):continue
        pairs.append((g,p,q,u,F,G))
    return asword(x,completed),dict(hi=hi,lo=low,pairs=pairs,seed=seed,plant=plant,kind='M16',W=len(pairs),prefix=W)


class Builder:
    def __init__(self,x,y,k,p):
        self.ops=[];self.n=0;self.occupied=set()
        self.k=k
        self.expose=[('CX',16+7*j,17+7*j) for j in range(5)]
        self.ops.extend(self.expose)
        M=1<<p;H=(A+M-1)//M
        self.low={1<<i:i for i in range(p)}
        self.hi={};self.stack=[];self.live=[]
        add(self.hi,(1<<H)-1,1<<128)
        def take(w,v):
            if add(self.hi,v,1<<w) is None:self.live.append((w,v))
        if k:
            assert np.array_equal(gauge(x),gauge(y))
            if p==4:
                g=gauge(x)
                assert np.array_equal(g,g[::16][np.arange(A)//16])
                hw=[(17+7*j,bpack(g[::16,j])) for j in range(5)]
            else:hw=[]
        else:hw=[]
        for i in range(11-p):take(i+p,mono(H,1<<i))
        for w,v in hw:take(w,v)
        for i in range(H):
            if len(self.hi)==H:break
            w,v=self.live[i]
            for u,t in self.live[:i]:
                if solve(self.hi,v&t) is not None:continue
                q=self.alloc()
                self.ops.append(('CCX',u,w,q))
                self.stack.append((u,w,q))
                take(q,v&t)
                if len(self.hi)==H:break
        assert len(self.hi)==H
    def alloc(self):
        w=next(i for i in range(46,128) if i not in self.occupied)
        self.occupied.add(w)
        return w
    def erase(self,a,b,t):
        self.ops.extend([('HMR',t,self.n),('CZ_IF',a,b,self.n)])
        self.n+=1;self.occupied.remove(t)
    def open(self,a,b):
        assert a&b==0 and a|b not in self.low
        t=self.alloc()
        self.ops.append(('CCX',self.low[a],self.low[b],t))
        self.low[a|b]=t
    def close(self,a,b):
        self.erase(self.low[a],self.low[b],self.low.pop(a|b))
    def parity(self,x,t):
        assert not x>>t&1
        for w in bits(x):self.ops.append(('X',t) if w==128 else ('CX',w,t))
    def fan(self,controls,mask):
        for j in bits(mask):self.parity(controls,wire(j))
    def prod(self,v1,v2,mask,p,q):
        # Both masks contain their own pivot, and neither uses the other.
        assert (v1>>p)&1 and (v2>>q)&1 and not (v2>>p)&1 and not (v1>>q)&1
        t,*rest=[wire(j) for j in bits(mask)]
        for w in rest:self.ops.append(('CX',t,w))
        self.parity(v1^(1<<p),p);self.parity(v2^(1<<q),q)
        self.ops.append(('CCX',p,q,t))
        self.parity(v2^(1<<q),q);self.parity(v1^(1<<p),p)
        for w in rest:self.ops.append(('CX',t,w))
    def done(self):
        for op in reversed(self.stack):self.erase(*op)
        assert not self.occupied
        self.ops.extend(self.expose[::-1])
        return self.ops

def emit16(x,y,k,plan):
    b=Builder(x,y,k,4)
    h=plan['hi'].copy();l=plan['lo'].copy()
    tt=[mono(16,i) for i in range(16)]
    for g,p,q,u,F,G in plan['pairs']:
        corr=xor(tt,p)&xor(tt,q)
        for j in bits(u):
            h[j]^=F&G
            l[j]^=corr
    for j,v in enumerate(h):b.fan(solve(b.hi,v),1<<j)
    low=[anf(v,4) for v in l]
    seen=set()
    def correct():
        for m,a in b.low.items():
            if m not in seen:
                b.fan(1<<a,sum(((z>>m)&1)<<i for i,z in enumerate(low)))
                seen.add(m)
    b.fan(1<<128,sum((v&1)<<j for j,v in enumerate(low)))
    def stage(g):
        correct()
        p0,q0=GROUPS[g]
        for group,p,q,u,F,G in plan['pairs']:
            if group!=g:continue
            s=sum(1<<b.low[i] for i in bits(p))
            t=sum(1<<b.low[i] for i in bits(q))
            b.prod(s^solve(b.hi,G),t^solve(b.hi,F),u,next(bits(s&~t)),next(bits(t&~s)))
    # At width 128 there are exactly two spare wires. Recompute 3 once
    # to clear 7 after the 15 stage, using only quadratic phase repair.
    b.open(1,2);b.open(3,4);stage(0);b.close(1,2)
    b.open(7,8);stage(5);b.close(7,8)
    b.open(1,2);b.close(3,4);b.close(1,2)
    for i,first,second in [(1,(1,4),(5,8)),(2,(2,4),(6,8)),(3,(1,8),(9,2)),(4,(2,8),(4,8))]:
        b.open(*first);b.open(*second);stage(i);b.close(*second);b.close(*first)
    assert len(seen)==15 and len(b.stack)==80
    return b.done()
def emit32(x,y,k,plan):
    b=Builder(x,y,k,5)
    ops=[]
    for j in range(1,32):
        i=j&-j
        if i!=j:
            b.open(i,i^j)
            ops.append((i,i^j))
    low={}
    add(low,(1<<32)-1,1<<128)
    for j,w in b.low.items():add(low,mono(32,j),1<<w)
    for j,v in enumerate(plan['hi']):b.fan(solve(b.hi,v),1<<j)
    for j,v in enumerate(plan['lo']):b.fan(solve(low,v),1<<j)
    for F,P,s in plan['terms']:
        h,l=solve(b.hi,F),solve(low,P)
        if not (h and l):continue
        if h==1<<128:b.fan(l,s)
        elif l==1<<128:b.fan(h,s)
        else:b.prod(h,l,s,next(bits(h)),next(bits(l)))
    for p in ops[::-1]:b.close(*p)
    assert len(b.stack)==40
    return b.done()
def emit(x,y,k,plan):return (emit16 if plan['kind']=='M16' else emit32)(x,y,k,plan)
def public(x):
    return [bpack((np.arange(len(x))%A)>>i&1) for i in range(11)]+[bpack(col>>i&1) for col in x.T for i in range(7)]
def replay(ops,pre,post,drop=None,extra=()):
    live=pre+[0]*82
    ones=(1<<(2*A))-1
    phase=[]
    for i,op in enumerate(itertools.chain(ops,extra)):
        if i==drop:continue
        g,a=op[:2]
        if g=='X':live[a]^=ones
        elif g=='CX':live[op[2]]^=live[a]
        elif g=='CCX':live[op[3]]^=live[a]&live[op[2]]
        elif g=='HMR':
            assert op[2]==len(phase) and a>=46
            phase.append(live[a]);live[a]=0
        elif g=='CZ_IF':
            assert 0<=op[3]<len(phase)
            phase[op[3]]^=live[a]&live[op[2]]
        else:raise ValueError(op)
    def cnt(xs):
        t=0
        for x in xs:t|=x
        return t.bit_count()
    err=[x^y for x,y in zip(live,post+[0]*82,strict=True)]
    return dict(address=cnt(err[:11]),word=cnt(err[11:46]),scratch=cnt(err[46:]),phase=cnt(phase))
def proof(ops,x,y):
    pre=public(np.vstack((x,y)));post=public(np.vstack((y,x)))
    hist=Counter(op[0] for op in ops)
    maxq=45
    assert len(ops)<=699050
    for op in ops:
        g=op[0]
        assert len(op)==dict(X=2,CX=3,CCX=4,HMR=3,CZ_IF=4)[g]
        wires=op[1:-1] if g in ('HMR','CZ_IF') else op[1:]
        assert min(wires)>=0 and max(wires)<128 and len(set(wires))==len(wires)
        maxq=max(maxq,max(wires))
    errors=replay(ops,pre,post)
    assert not any(errors.values()),errors
    mutants={}
    for tag,q in [('address',0),('word',11),('scratch',46)]:
        fault=('X',q)
        bad=replay(ops,pre,post,extra=(fault,))
        assert bad[tag]>0
        mutants[tag]=dict(appended=fault,errors=bad)
    for g in ['CCX','CX','CZ_IF']:
        for i,op in enumerate(ops):
            if op[0]!=g:continue
            bad=replay(ops,pre,post,drop=i)
            if any(bad.values()):
                mutants[g]=dict(deleted=i,errors=bad)
                break
        assert g in mutants
    return dict(ccx=hist['CCX'],Q=maxq+1,counts=dict(hist),Z_POW=0,transitions=2*A,errors=errors,mutants=mutants)


def partial_factor(X,free,rng):
    # Build one slice as a span of low vectors. Each next row uses any
    # coefficient vector satisfying just its observed entries.
    rows=rowints(X);masked=rowints(free)
    def trial(order,rotate):
        V=[];U=[]
        for h in order:
            m=((1<<32)-1)^masked[h]
            S={}
            for j,v in enumerate(V):add(S,v&m,1<<j)
            c=solve(S,rows[h]&m)
            if c is None:
                U.append(1<<h)
                V.append((rows[h]&m)^((rng.getrandbits(32) if rotate else 0)&masked[h]))
            else:
                for j in bits(c):U[j]|=1<<h
        return list(zip(U,V))
    order=sorted(range(len(rows)),key=lambda i:masked[i].bit_count())
    choices=[trial(order,False)]
    if any(masked):
        choices.append(trial(order,True))
        order.sort(key=lambda i:masked[i].bit_count()+rng.uniform(0,5))
        choices.append(trial(order,True))
    return min(choices,key=len)
def factor32(d,free,seed=400):
    width=d.shape[1];rng=random.Random(seed)
    v=d[:-1].reshape(46,32,width)
    obs=~free[:-1].reshape(v.shape)
    # Choose the axes with masked majorities. Last h=46 has just l=0.
    lo=np.zeros((32,width),'u1')
    for _ in range(3):
        hi=((obs&(v^lo)).sum(1)*2>obs.sum(1)).astype('u1')
        lo=((obs&(v^hi[:,None])).sum(0)*2>obs.sum(0)).astype('u1')
    residual=v^hi[:,None]^lo
    common=dict(hi=rowints(np.vstack((hi,d[-1]^lo[0])).T),lo=rowints(lo.T),kind='M32')
    def finish(prefix):
        terms=prefix.copy()
        for j in range(width):
            terms.extend((u,l,1<<j) for u,l in partial_factor(residual[:,:,j],~obs[:,:,j],rng))
        return dict(**common,terms=terms,peel=len(prefix))
    best=finish([])
    log=[(0,len(best['terms']),int(np.count_nonzero(residual&obs)))]
    # Alternating exact coordinate steps for the Hamming gain of a GF(2)
    # outer product. Unknown entries have zero weight throughout peeling.
    gen=np.random.default_rng(seed)
    prefix=[]
    for i in range(1,118):
        a=(2.*residual-1)*obs
        z=gen.integers(0,2,(4,width)).astype(float)
        y=gen.integers(0,2,(4,32)).astype(float)
        for _ in range(4):
            x=(np.einsum('hlj,rl,rj->rh',a,y,z,optimize=True)>0).astype(float)
            y=(np.einsum('hlj,rh,rj->rl',a,x,z,optimize=True)>0).astype(float)
            gains=np.einsum('hlj,rh,rl->rj',a,x,y,optimize=True)
            z=(gains>0).astype(float)
        gains=(gains*z).sum(1)
        j=gains.argmax()
        u,l,s=x[j].astype('u1'),y[j].astype('u1'),z[j].astype('u1')
        if gains[j]<=0:
            # Empty coordinate basin. Start at the most populated observed fiber.
            count=((residual&obs).sum(2))
            if count.max()==0:break
            ia,ib=np.unravel_index(count.argmax(),count.shape)
            u[:]=0;l[:]=0;u[ia]=l[ib]=1
            s=(residual&obs)[ia,ib].copy()
        residual^=u[:,None,None]*l[None,:,None]*s
        prefix.append((bpack(u),bpack(l),bpack(s)))
        if i in (16,64,104,109,117):
            left=int(np.count_nonzero(residual&obs))
            trial=finish(prefix) if i in (16,64,104,117) else None
            log.append((i,len(trial['terms']) if trial else None,left))
            if trial and len(trial['terms'])<len(best['terms']):best=trial
    best['curve']=log
    z=reconstruct(best)
    assert not np.any((z^d)&~free)
    return z,best
def reconstruct(plan):
    hi=np.stack([unpack(z,47) for z in plan['hi']],axis=1)
    lo=np.stack([unpack(z,32) for z in plan['lo']],axis=1)
    data=hi[:,None]^lo
    for u,l,t in plan['terms']:
        data^=unpack(u,47)[:,None,None]*unpack(l,32)[None,:,None]*unpack(t,data.shape[-1])
    return data.reshape(-1,data.shape[-1])[:A].copy()
def cprank_slices(z):
    terms=[]
    for j in range(z.shape[1]):
        S={};U=[];V=[]
        for h,row in enumerate(rowints(z[:-1,j].reshape(46,32))):
            c=solve(S,row)
            if c is None:
                c=1<<len(U);add(S,row,c);U.append(0);V.append(row)
            for i in bits(c):U[i]|=1<<h
        terms.extend((u,v,1<<j) for u,v in zip(U,V))
    return terms
def cluster(X,free,seed=40):
    """Conflicting partial rows are adjacent. Explicit clique and proper coloring."""
    mask=(1<<30)-1
    care=np.array(rowints(~free),'u4')
    val=np.array(rowints(X),'u4')&care
    adj=[bpack((care&care[i]&(val^val[i]))!=0) for i in range(A)]
    deg=[b.bit_count() for b in adj]
    order=sorted(range(A),key=lambda j:-deg[j])
    cl=[]
    for st in order[:4]:
        sub=[st];avail=adj[st]
        while avail:
            i=max(bits(avail),key=lambda j:(adj[j]&avail).bit_count()) if st==order[0] else next(j for j in order if avail>>j&1)
            sub.append(i);avail&=adj[i]
        if len(sub)>len(cl):cl=sub
    assert all(adj[i]>>j&1 for i,j in itertools.combinations(cl,2))
    def color(seq):
        Z=[];todo=(1<<A)-1
        for i in seq:
            if not (todo>>i)&1:continue
            group=[i];todo^=1<<i
            can=todo&~adj[i]
            while can:
                j=max(bits(can),key=lambda j:(((~adj[j])&can).bit_count(),deg[j]))
                group.append(j);todo^=1<<j;can=can&todo&~adj[j]
            Z.append(group)
        return Z
    rng=random.Random(seed)
    groups=min([color(order),color(cl+order),color(sorted(order,key=lambda j:rng.random()*8-deg[j]))],key=len)
    labels=np.empty(A,int);lookup=[]
    for i,group in enumerate(groups):
        labels[group]=i
        pattern=np.bitwise_or.reduce(val[group])
        locked=np.bitwise_or.reduce(care[group])
        maj=(X[group].sum(0)*2>len(group))
        lookup.append(int(pattern)|(bpack(maj)&~int(locked)))
    lut=np.array(lookup,'u4')
    assert not np.any((lut[labels]^val)&care)
    return dict(clique=cl,count=len(groups),labels=labels,code=lut,merged_sizes=list(map(len,groups)))
def template32(d,free,c,K):
    """Select most used prototypes and correct only mismatching specified bits.
    Explicitly account for the address-to-class functions and residual.
    """
    used=np.argsort(-np.array(c['merged_sizes']),kind='stable')[:K]
    book=c['code'][used]
    care=np.array(rowints(~free),'u4')
    val=np.array(rowints(d),'u4')
    loss=np.bitwise_count((val[:,None]^book)&care[:,None])
    lbl=loss.argmin(1)
    rem=(val^book[lbl])&care
    mapped=book[lbl]
    p=((mapped[:,None]>>np.arange(30))&1).astype('u1')
    r=((rem[:,None]>>np.arange(30))&1).astype('u1')
    # Direct one-hot class indicators. Each has a Boolean rank decomposition.
    cls=[]
    for k,s in enumerate(book.tolist()):
        if not s:continue
        one=(lbl==k)[:,None]
        cls.extend((u,v,s) for u,v,_ in cprank_slices(one))
    # Fuse class indicators into output bits if that costs less.
    joint=cprank_slices(p)
    residual=cprank_slices(r)
    terms=min([cls,joint],key=len)+residual
    plan=dict(kind='templates',hi=[int(t)<<46 for t in (p[-1]^r[-1])],lo=[0]*30,
        terms=terms,K=K,classes=int(len(book)),onehot_rank=len(cls),fused_rank=len(joint),
        residual_rank=len(residual),corrections=int(r.sum()),fixed_rows=int((rem!=0).sum()))
    assert np.array_equal(reconstruct(plan),p^r)
    assert not np.any((p^r^d)&~free)
    return p^r,plan


def weighted16(x,y,importance,seed=409,plant=5):
    """For every prefix, greedily enforce equations by decreasing importance.
    Solve all prefixes at once: the lowest remaining pivot is the first
    coordinate at which that constraint becomes independent of prior ones.
    Exact paired interpolants, never estimated gate counts in replay.
    """
    d=mat(x^y)
    values=rowints(d[:-1].reshape(92,-1))
    importance=importance[:-1].reshape(92,480)
    hard=np.argsort(-np.sort(importance,axis=1)[:,105],kind='stable').tolist()
    z=values[hard[0]]
    anchors=tuple(values[j]^z for j in hard[1:plant+1])
    vals,desc=basis16(seed,anchors)
    coeff=[]
    for h in range(92):
        rhs=values[h]^z
        S=[None]*480
        for j in np.argsort(-importance[h],kind='stable').tolist():
            a=vals[j];b=rhs>>j&1
            while a:
                i=(a&-a).bit_length()-1
                item=S[i]
                if item is None:
                    S[i]=a,b
                    break
                a^=item[0];b^=item[1]
            assert a
        coeff.append(S)
    low=[sum(((z>>(j+30*l))&1)<<l for l in range(16)) for j in range(30)]
    def at(prefix):
        sol=[]
        for S in coeff:
            v=0
            for i in range(29+2*prefix,-1,-1):
                a,b=S[i]
                if (a&v).bit_count()%2!=b:v|=1<<i
            sol.append(v)
        arr=np.array([unpack(v,480) for v in sol])
        pred=(arr@V)&1
        completed=np.vstack(((pred^unpack(z,480)).reshape(-1,30),d[-1:]))
        hi=[sum(((v>>j)&1)<<i for i,v in enumerate(sol))|((int(d[-1,j])^(low[j]&1))<<92) for j in range(30)]
        pairs=[]
        for i,(g,p,q,u) in enumerate(desc[:prefix]):
            F,G=[sum(((v>>j)&1)<<h for h,v in enumerate(sol)) for j in (30+2*i,31+2*i)]
            if F|G:pairs.append((g,p,q,u,F,G))
        return asword(x,completed),dict(hi=hi,lo=low,pairs=pairs,seed=seed,plant=plant,kind='M16',W=len(pairs),prefix=prefix,weighted=True)
    V=np.array([unpack(a,480) for a in vals]).T.copy()
    return at


def weighted8(x,y,importance,plant=8,seed=409):
    """Additional M=8 weighted completion, with arbitrary low Boolean forms.
    The read-only Astra streaming scheduler receives exact common-fan planes.
    """
    r=random.Random(seed)
    d=mat(x^y)
    obs=rowints(d[:-1].reshape(184,240))
    imp=importance[:-1].reshape(184,240)
    hardest=np.argsort(-np.sort(imp,axis=1)[:,34],kind='stable')
    low=obs[hardest[0]]
    cols=[];store=[];base={}
    def addcol(v):
        assert add(base,v) is None
        cols.append(v)
    def outer(u,l):return sum(u<<(30*(i+1)) for i in bits(l))
    for j in range(30):addcol(sum(1<<(j+30*l) for l in range(8)))
    def pair(s,p):
        c=outer(s,p)
        if solve(base,c) is not None:return False
        for _ in range(20):
            q=r.randrange(1,128)
            t=outer(s,q)
            if solve(base,t) is not None or solve(base,t^c) is not None:continue
            addcol(c);addcol(t)
            store.append((s,p,q))
            return True
        return False
    for h in hardest[1:plant+1]:
        a=obs[h]^low
        for i in range(7):
            t=((a>>(30*(i+1)))^a)&((1<<30)-1)
            if not pair(t,1<<i) and solve(base,outer(t,1<<i)) is None:raise ValueError('plant8')
    for _ in range(600):
        if len(cols)==240:break
        pair(r.randrange(1,1<<30),r.randrange(1,128))
    assert len(cols)==240
    V=np.stack([unpack(v,240) for v in cols])
    vals=rowints(V.T)
    eqs=[]
    for h in range(184):
        rhs=obs[h]^low
        S=[None]*240
        for j in np.argsort(-imp[h],kind='stable').tolist():
            a=vals[j];b=rhs>>j&1
            while a:
                i=(a&-a).bit_length()-1
                el=S[i]
                if not el:
                    S[i]=a,b
                    break
                a^=el[0];b^=el[1]
            assert a
        eqs.append(S)
    def variant(n):
        U=[]
        for S in eqs:
            v=0
            for i in range(29+2*n,-1,-1):
                a,b=S[i]
                if (a&v).bit_count()%2!=b:v|=1<<i
            U.append(v)
        arr=np.array([unpack(v,240) for v in U])
        result=((arr@V)&1)^unpack(low,240)
        complete=np.vstack([result.reshape(1472,30),d[-1:]])
        projected=arr^arr[0]
        planes=[]
        for i,(s,p,t) in enumerate(store[:n]):
            u,v=[bpack(projected[:,j]) for j in (30+2*i,31+2*i)]
            if u|v:planes.append((s,p,t,u,v))
        return asword(x,complete),(planes,210-2*len(planes))
    return variant

