# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
# Modified by Astra 96. Extracted math and symbolic functions. See NOTICE.
import time,os,json,random,itertools,math
from pathlib import Path
import numpy as np
import leader as l
import cache89, follower93 as f
from gates77 import InvolutionBuilder
from columns93 import pack,unpack,bits,xor,mixes,colbasis,gd,dbits,ends
from leader import _add as add, _solve as solve, _span as span, _lookup as lookup, _gf2_nullspace as null
from itertools import combinations
def highbase(w,gauges,H):
    r={128:(1<<(H+1))-1}
    r.update({w+i:pack(np.arange(H+1)>>i&1) for i in range(11-w)})
    r.update(gauges)
    return r
def vals(x):return [pack(w) for w in x.T]
def projected(v,n):
    return v&((1<<n)-1)
def anf(v,n):
    for j in range(n):
        for i in range(1<<n):
            if (i>>j)&1 and v>>(i^(1<<j))&1:v^=1<<i
    return v
def flin(coeff,q):
    r=0
    for j in bits(coeff):r^=q[j]
    return r
def compiler(j,w,raw,out,base,events,pre=(),post=(),ccz=False):
    """Emit the actual logical gate stream from a selected live cache schedule.
    First pass fixes all pure-axis residues, second pass writes the gate operands.
    """
    M=1<<w
    hi=vals(raw[::M]);lo=vals(raw[:M])
    hist=list(base.values())
    q=base.copy()
    mon=[pack(np.arange(M)&i==i) for i in range(M)]
    for op,*z in events:
        if op=='new':
            i,a,b,v=z
            assert v==flin(a,q)&flin(b,q)
            q[i]=v;hist.append(v)
        elif op=='C':
            a,b=z;q[b]=q.get(b,0)^q[a]
            if not q[b]:del q[b]
        elif op=='M':del q[z[0]]
        elif op=='pair':
            s,y,t,u,v=z
            F=flin(u,q);G=flin(v,q)
            assert not (F|G|y|t)&1
            qq=xor(mon,y)&xor(mon,t)
            for i in bits(s):hi[i]^=F&G;lo[i]^=qq
        else:assert op in ('low','clear','mixed')
    assert q==base
    b={}
    for i,c in enumerate(hist):add(b,c,1<<i)
    hf=[0]*len(hist);lf=[0]*M
    for i,v in enumerate(hi):
        a=solve(b,v)
        assert a is not None,('unsolved',i,len(b),len(hist))
        for t in bits(a):hf[t]|=1<<i
        for t in bits(anf(lo[i],w)&~1):lf[t]|=1<<i
    dim=len(b)
    g=InvolutionBuilder(11,7,j)
    def fan(w,s):
        for t in bits(s):
            if w==128:g.add('X',out[t])
            else:g.add('CX',w,out[t])
    for gate in pre:g.add(*gate)
    low={1<<t:t for t in range(w)}
    for t,b0 in low.items():fan(b0,lf[t])
    for i,c in enumerate(base):fan(c,hf[i])
    n=len(base);W=L=0
    wires={}
    for op,*z in events:
        if op=='new':
            t,a,b,_=z
            assert g.emit_product_to_target(list(bits(projected(a,128))),a>>128,list(bits(projected(b,128))),b>>128,t)==1
            fan(t,hf[n]);n+=1
        elif op=='C':g.add('CX',*z)
        elif op=='M':g.emit_hmr_and_repair(*z)
        elif op=='mixed':
            # Shared a_0 times a nonconstant middle monomial, reused at depth two.
            t,mid,extra,free_mask=z
            U=list(bits(projected(mid,128)))
            assert g.emit_product_to_target(U,mid>>128,[0],0,t)==1
            L+=1
            fan(t,free_mask)
            for top,s in extra:
                assert g.emit_product_fanout_inplace([t],0,list(bits(projected(top,128))),top>>128,[out[r] for r in bits(s)])==1
                W+=1
            g.emit_hmr_and_quad_phase(t,U,mid>>128,[0],0)
        elif op=='low':
            t,a,b,c=z
            assert t==a|b and a&b==0 and t not in low
            low[t]=c;wires[t]=a,b
            g.add('CCX',low[a],low[b],c);fan(c,lf[t]);L+=1
        elif op=='clear':
            t=z[0];a,b=wires.pop(t)
            c=low.pop(t)
            if a in low and b in low:g.emit_hmr_and_repair(c,[(low[a],low[b])])
            else:
                assert ccz and t.bit_count()==3
                r=g.next_bit;g.next_bit+=1
                g.add('HMR',c,r);g.add('CCZ',*bits(t),r)
        elif op=='pair':
            s,y,t,u,v=z
            def args(zmask,lmask):return list(bits(projected(zmask,128)))+[low[f] for f in bits(lmask)]
            assert g.emit_product_fanout_inplace(args(v,y),v>>128,args(u,t),u>>128,[out[r] for r in bits(s)])==1
            W+=1
    assert not wires and g.ccx_count==W+L+len(hist)-len(base)
    for gate in post:g.add(*gate)
    return g.ops,dict(hi=len(hist)-len(base),W=W,lo=L,span_high=dim,free_high=len(base))
def gauged(j):
    return [('CX',16+7*i,17+7*i) for i in range(j)]
def low_group(cols,slots):
    L={1,2,4,8};build=[]
    for t in cols:
        if t in L:continue
        a,b=f.factors(t,sorted(L))
        build.append(('low',t,a,b,slots[len(build)]));L.add(t)
    return build
def finish_low(build):return [('clear',t) for _,t,*_ in reversed(build)]
def emit47pair(p,cols,B):
    s,a,b,F,G=p
    u,v=solve(B,F),solve(B,G)
    assert u is not None and v is not None
    return ('pair',s,sum(1<<cols[i] for i in bits(a)),sum(1<<cols[i] for i in bits(b)),u,v)
def axes(perm):
    return [[sum(1<<perm[j] for j in bits(u)) for u in g] for g in f.G555]

def lift(v,T,H):return v|(((T&v).bit_count()%2)<<H)
def rref_kernel(cols,n,targets):
    """Solve dot(coeff_i, t) = targets[i] on n bits. Return point and basis."""
    B={}
    for v,z in zip(cols,targets):
        r=add(B,v,int(z))
        assert not r
    def complete(m,t):
        for j in sorted(B):
            v,b=B[j]
            if ((m&v).bit_count()^(t*b))&1:m|=1<<j
        return m
    return complete(0,1),[complete(1<<j,0) for j in range(n) if j not in B]
def extension(d,bas,pairs,H,w):
    """Hyperplane on high functions. Solve the induced vector of quadratic equations."""
    mask=(1<<H)-1
    pure=vals(d[::1<<w])
    for s,a,b,F,G in pairs:
        for i in bits(s):pure[i]^=F&G
    # Constraints external to the fanout image are linear.
    lin=list(bas)
    # #101: for each extra legal low address, the final mixed difference is
    # a linear constraint on the same terminal functional. Missing cells impose none.
    assert H==(len(d)-1)//(1<<w)
    mixed=mixes(d,1<<w)
    for low in range(1,len(d)-(H<<w)):
        lin.extend(vals(mixed[low::1<<w]))
    fans=span(p[0] for p in pairs)
    _,kernel=rref_kernel([x[0] for x in fans.values()],len(pure),[0]*len(fans))
    lin.extend(xor(pure,i) for i in kernel)
    pt,basis=rref_kernel([v&mask for v in lin],H,[v>>H for v in lin])
    def form(t):
        result=sum(((z&t).bit_count()%2)<<i for i,z in enumerate(pure))
        for s,a,b,F,G in pairs:
            if (t&F).bit_count()&1 and (t&G).bit_count()&1:result^=s
        return result
    offset=sum((v>>H)<<i for i,v in enumerate(pure))
    # Restrict to at most 36 parameters. Lookup (x,y) with
    # q(x+y) = q(x) + q(y) + polar(x,y), low assignment x enumerated in bitslices.
    n=len(fans)
    if len(basis)<n+1:raise ValueError("insufficient free terminal variables")
    basis=basis[:n+5]
    c=form(pt)^offset
    L=[form(pt^e)^offset^c for e in basis]
    p=[[0]*len(basis) for i in basis]
    for i,e in enumerate(basis):
        for j in range(i):
            p[i][j]=p[j][i]=form(pt^e^basis[j])^offset^c^L[i]^L[j]
    # Accumulate residues on 2^u inner assignments per step in a binary Gray walk.
    # A toggle changes the vector by an affine function, looked up in small blocks.
    u=min(n,15)
    allx=(1<<(1<<u))-1
    xx=[(allx//((1<< (1<<j))+1))<<(1<<j) for j in range(u)]
    low=[]
    for a0 in range(0,u,8):
        tab=[0]
        for x in xx[a0:a0+8]:tab.extend([y^x for y in tab])
        low.append(tab)
    pos=list(fans)
    def row(j,zs):return sum(((x>>j)&1)<<i for i,x in enumerate(zs))
    base=[]
    for j in pos:
        z=allx*((c>>j)&1)
        for i in range(u):
            if (L[i]>>j)&1:z^=xx[i]
            for k in range(i):
                if (p[i][k]>>j)&1:z^=xx[i]&xx[k]
        base.append(z)
    wts=[]
    for v in p[u:]:
        rr=[]
        for j in pos:
            f0=row(j,v[:u]);value=low[0][f0&255]
            if u>8:value^=low[1][f0>>8]
            rr.append(value)
        wts.append(rr)
    lh=L[u:];q=[v[u:] for v in p[u:]]
    cur=0;z=0
    for step in range(1<<(len(basis)-u)):
        if step:
            k=(step&-step).bit_length()-1
            cur^=lh[k]^xor(q[k],z)
            z^=1<<k
            base=[x^y for x,y in zip(base,wts[k])]
        acc=allx
        for j,v in zip(pos,base):
            if cur>>j&1:acc&=v
            else:acc^=acc&v
            if not acc:break
        if acc:
            z0=((acc&-acc).bit_length()-1)|(z<<u)
            T=pt^xor(basis,z0)
            assert form(T)==offset
            return T,step
    raise ValueError('tail system')
