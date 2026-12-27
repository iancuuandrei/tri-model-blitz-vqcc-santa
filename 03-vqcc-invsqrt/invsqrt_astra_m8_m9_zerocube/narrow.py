# SPDX-License-Identifier: Apache-2.0
"""A constructive narrower-field experiment. Generate arithmetic care sets, interpolate ANFs."""
from core import *
from prefix import anf
from itertools import combinations
from functools import lru_cache
def relation(m,W):
    # Interval endpoints suffice for the bit at W-1 since the interval width is below 2^(W-1).
    data={j:[] for j in range(W-3,24)}
    for v in range(1<<m):
        d=(2<<m)+2*v+1
        a=max(-(1<<(26-m)),-(1<<27)//(d+1)-32,(d<<(25-m))-(1<<27))
        b=min((1<<(26-m))-1,(1<<27)//(d-1)+32)
        bands=[(a+(1<<27),b+(1<<27),0)]
        for j in range(25,W-4,-1):
            nxt=[]
            for l,r,old in bands:
                for s in [0,1]:
                    L=max(0,l) if s==0 else l
                    H=r if s==0 else min(-1,r)
                    if L>H:continue
                    assert j<24 or s==0
                    if j<24:
                        for u in set([L,H]):
                            data[j].append((v,u>>(W-1)&1,s^old))
                    inc=(1-2*s)*(d<<(j-m))
                    nxt.append((L-inc,H-inc,s))
            bands=nxt
    return data

@lru_cache(None)
def quotient(m,minbit=14):
    # Dyadic bins that contain y = 2^36/sqrt(n) with 16 extra units on both sides.
    z=[]
    for v in range(1<<m):
        q=(1<<m)+v
        lo=max(1<<25,(1<<(26+m))//(q+1)-16)>>(minbit-1)
        hi=min((1<<26)-1,(1<<(26+m))//q+16)>>(minbit-1)
        z.extend((v,y<<(minbit-1)) for y in range(lo,hi+1))
    v,y=np.array(z,dtype=np.int64).T
    return ({i:(v>>(i-22+m))&1 for i in range(22-m,22)},
            {i:(y>>(i-1))&1 for i in range(minbit,26)})
def form(xs,y):
    # Try a small number of deterministic column orders; prefer sparse polynomials.
    t=anf(xs,y,dmax=len(xs))
    if t is None:return
    return [tuple(i) for i in t]
@lru_cache(None)
def hforms(m,W):
    result={}
    for j,states in relation(m,W).items():
        v,b,z=np.array(states,dtype=np.int64).T
        for nw in range(1,m+1):
            f=form([(v>>i)&1 for i in range(m-1,m-1-nw,-1)]+[b],z)
            if f is not None:break
        assert f is not None,(m,W,j)
        result[j]=(nw,f)
    return result
@lru_cache(None)
def digit(m,j):
    q,w=quotient(m)
    for nw in range(1,m+1):
        a=form([q[21-i] for i in range(nw)]+[w[j-1]],w[j])
        if a is not None:return nw,a
    raise ValueError((m,j))
@lru_cache(None)
def recover(m,W,j):
    q,w=quotient(m)
    b=j-6
    avail=max(W-8,22-m)
    for nw in range(2,j-13):
        for low in range(1,avail-22+m+2):
            qlist=list(range(21,b,-1))+list(range(avail,avail-low,-1))
            wlist=list(range(j,j-nw,-1))
            a=form([q[i] for i in qlist]+[w[i] for i in wlist],q[b])
            if a is not None:return qlist,wlist,a
    raise ValueError(('restore',m,W,j))
def monomial(c,controls,t,dirty):
    if len(controls)==0:c.x(t);return
    if len(controls)==1:c.cx(controls[0],t);return
    if len(controls)==2:c.ccx(*controls,t);return
    a,b,*tail=controls
    if c.free:
        z=c.and_compute(a,b)
        monomial(c,[z]+tail,t,dirty)
        c.and_erase(a,b,z);return
    h=(len(controls)+1)//2
    z=dirty[0]
    for _ in range(2):
        monomial(c,controls[:h],z,dirty[1:]+controls[h:])
        monomial(c,[z]+controls[h:],t,dirty[1:]+controls[:h])
def apply(c,ins,t,terms,dirty):
    from logic import plain
    assert t not in ins and not set(ins+[t])&set(dirty)
    # Peel off affine and quadratic terms, then share a subproduct in the other terms.
    plain(c,t,ins,[term for term in terms if len(term)<=2])
    rest=[term for term in terms if len(term)>2]
    while rest:
        if c.free and len(rest)>1:
            from collections import Counter
            pair,count=Counter(p for term in rest for p in combinations(term,2)).most_common(1)[0]
            if count>=2:
                left=[e for e in rest if set(pair)<=set(e)]
                rest=[e for e in rest if e not in left]
                a,b=(ins[i] for i in pair)
                z=c.and_compute(a,b)
                apply(c,ins+[z],t,[tuple(i for i in e if i not in pair)+(len(ins),) for e in left],dirty)
                c.and_erase(a,b,z)
                continue
        term=rest.pop()
        monomial(c,[ins[i] for i in term],t,dirty)

def emit_main(c,U,v,spec):
    m=len(v);W=spec['W'];head=hforms(m,W)
    c.tag('MAIN_PREFIX')
    reg=U+c.alloc(W-len(U))
    src=[ONE]+v+[ONE]
    for w in reg[len(U):]:c.cx(U[-1],w)
    for j in (25,24):row(c,None,src,reg[j-m:])
    c.owed={j:c.bit() for j in range(W-1,25)}
    def frame(n,terms,flip,debts):
        p=len(c.ops)
        z=reg[W-3-m]
        for w in reg[W-2-m:-1]:c.cx(z,w)
        if flip:c.x(z)
        apply(c,v[::-1][:n]+[reg[-1]],z,terms,reg[:6])
        for w in reg[W-2-m:-1]:c.cx(z,w)
        if debts:
            rev=c.mirror(c.ops[p:])
            def restore():
                for j in debts:c.z(z,c.owed[j])
                c.ops.extend(rev)
                for j in debts:c.z(z,c.owed[j])
            c.install(p,restore)
    for j in range(23,W-4,-1):
        frame(*head[j],j==23,list(range(j+3,25)))
        plus(c,src,reg[j-m:])
    c.x(reg[-1])
    frame(*digit(m,W-1),False,list(c.owed))
    c.x(reg[-1])
    c.tag('MAIN_FULL')
    for t in range(W-4-m,-1,-1):
        row(c,reg[t+m+3],src,reg[t:t+m+3])
    c.tag("MAIN_TAIL")

    mode=spec['mode']
    for j in range(1,m+1):
        s=reg[m+3-j]
        if j==2:ref=s
        win=reg[:m+3-j]
        sub=src[j:]
        if not mode or j>mode:row(c,s,sub,win,src[j-1]);continue
        for a in win:c.xor(a,ONE,s)
        if j<=2:
            if j==2:c.x(s)
            plus(c,sub,win,s)
            if j==2:c.x(s)
        else:
            a,b=src[j-2:j]
            c.xor(s,a,ref)
            plus(c,[a]+sub,[b]+win,s)
            c.xor(s,a,ref)
            c.xor(b,s,ref)
        for a in win:c.xor(a,ONE,s)
    c.extra=[]
    return reg,lambda:None

def high_digits(c,v,reg):
    m=len(v);W=len(reg)
    c.flip(reg[2:])
    word=reg[2:]
    M=v[::-1]
    pending=[]
    late=(m+W==29 and len(c.free)==2)
    roomy=len(c.free)>2
    for j in range(W-1,23+int(late)):
        nw,terms=digit(m,j)
        q=c.alloc()[0]
        apply(c,M[:nw]+[word[-1]],q,terms,reg[:6])
        word=word+[q]
        if roomy or (late and j==W-1):continue
        freed=M[27-j]
        pending.append((j,freed,c.hmr(freed)))
        c.free_([freed])
    from nested import nested
    from program import via,program
    if late:z=word[-1]
    else:
        z=c.alloc()[0]
        nested(c,M[:5]+[word[-1]],z,'w23')
        word=word+[z]
    w=c.alloc()[0]
    via(c,M[:4]+[z],w,program("w24"),reg[:2])
    c.ccx(M[1],w,M[0]);c.x(M[0])
    word=word+[w,M[0]]
    keep=3 if c.natural else 4
    marks=[]
    for q in v[-keep:-1]:
        marks.append(c.hmr(q))
        c.free_([q])
    def restore():
        bits={f'w{j+1}':x for j,x in enumerate(word)}
        bits.update({f'q{22-m+j}':x for j,x in enumerate(v)})
        for j,q in enumerate(v[-keep:-1]):
            c.reclaim([q]);prog=program(f'q{22-keep+j}')
            if late and j==0 and keep==4:
                Q,Y=quotient(m)
                for low in range(19,13,-1):
                    expr=form([Q[22-m]]+[Y[k] for k in range(low,26)],Q[18])
                    if expr is not None:break
                assert expr is not None
                apply(c,[v[0]]+word[low-1:],q,expr,reg[:6])
            else:via(c,[bits[x] for x in prog['inputs']],q,prog,reg[:2])
            c.z(q,marks[j])
        c.x(M[0]);c.ccx(M[1],w,M[0])
        for a,b in ([(w,24)] if late else [(w,24),(z,23)]):
            c.ops.append(('HMR',a,c.owed[b]))
            c.free_([a])
        for j,freed,debt in reversed(pending):
            c.reclaim([freed])
            qlist,wlist,terms=recover(m,W,j)
            inputs=[bits[f'q{i}'] for i in qlist]+[bits[f'w{i}'] for i in wlist]
            apply(c,inputs,freed,terms,reg[:6])
            c.z(freed,debt)
            a=word[j-1]
            c.ops.append(('HMR',a,c.owed[j]));c.free_([a])
        if late or roomy:
            a=word[W-2];c.ops.append(('HMR',a,c.owed[W-1]));c.free_([a])
        c.flip(reg[2:])
    return word,restore
