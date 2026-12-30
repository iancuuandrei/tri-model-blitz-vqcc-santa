# SPDX-License-Identifier: Apache-2.0
"""Isolated binary products, retained reciprocal and phase replays. No emitter.
Original decoder Syed Asad Ali (2026), restored-child method as in #76.
Pure tensor constructors from the Apache-2.0 prior council are read by name.
"""
from functools import cache
from types import SimpleNamespace
import ast,random
import numpy as np
from field import (SRC,PRIOR,X,I,CONJ,NC,TR,bits,mul,rawmul,power,rank,load,grid,sha,eval_at)

def select(path,functions,scope,constants=()):
    tree=ast.parse(path.read_text(encoding="utf-8-sig"))
    chosen=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in functions:
            chosen.append(node)
        if isinstance(node,ast.Assign) and getattr(node.targets[0],"id",None) in constants:
            chosen.append(node)
    assert len(chosen)==len(functions)+len(constants)
    exec(compile(ast.Module(body=chosen,type_ignores=[]),str(path),"exec"),scope)

def parity(x):
    return int(x).bit_count()&1

def schedule():
    scope=dict(cache=cache,parity=parity)
    select(SRC/"half_search.py",["rref","rowrep","lin"],scope)
    select(SRC/"inverse17.py",["coeff","schedule"],scope,["LINEAR","GATES","ORDER"])
    return scope["schedule"]()

def get_tensors():
    path=PRIOR/"neon_cross/check.py"
    scope=dict(M12=SimpleNamespace(mul=rawmul))
    select(path,["mul8","mul64","mul16","mul4","mul24","pow24","gf2_inv_cols",
        "apply_bin_rows","solve_gf2","build_tensor_gf64","build_tensor_gf16",
        "build_tensor_gf24","rows_from_cols","build_tower6"],scope,["INV16"])
    GF24=scope["build_tensor_gf24"]()[0]
    GF64=scope["build_tensor_gf64"]()
    GF12=load(SRC/"tower_terms.json")["terms"]
    for i in range(12):
        for j in range(12):
            assert tensor(GF12,1<<i,1<<j)==rawmul(1<<i,1<<j)
    return scope,GF24,GF12,GF64,sha(path.read_bytes())

def tensor(terms,a,b):
    v=0
    for u,w,z in terms:
        if parity(a&u) and parity(b&w):
            v^=z
    return v

def toplanes(words,n):
    return [int.from_bytes(np.packbits((words>>i)&1,bitorder="little"),"little") for i in range(n)]

def fromplanes(planes,n):
    ret=np.zeros(n,dtype=np.int32)
    for i,a in enumerate(planes):
        ret|=np.unpackbits(np.frombuffer(a.to_bytes((n+7)//8,"little"),dtype=np.uint8),
            bitorder="little")[:n].astype(np.int32)<<i
    return ret

def lin(planes,m):
    v=0
    for i in bits(m):
        v^=planes[i]
    return v

def accumulate(terms,a,b,dirty):
    # Functional binary rank-one gates. A nonzero output fanout uses a
    # dirty pivot, reversible CNOT conjugations and exactly one CCX.
    ans=dirty.copy()
    for u,w,z in terms:
        assert u and w and z
        g=lin(a,u)&lin(b,w)
        for i in bits(z):
            ans[i]^=g
    return ans

def table_small(scope,terms6):
    # Exhaustive value and HMR coefficient testing for the unmodified
    # fresh17(C,keep_w=True) and the two-gate retirement.
    tower=scope["build_tower6"]()
    apply=scope["apply_bin_rows"]
    m8=scope["mul8"]
    inv=[0]+[next(y for y in range(1,8) if m8(x,y)==1) for x in range(1,8)]
    swaps=[(v,inv[v]) for v in range(1,8) if v<inv[v]]
    assert len(swaps)==3
    x0,y0=swaps[-1]
    cols=[x0^y0]
    for b in (1,2,4):
        if rank(cols+[b])>len(cols):
            cols.append(b)
    to=scope["gf2_inv_cols"](cols,3)
    raw=[(6,5),(2,4),(7,6),(1,3),(4,1),(5,2)]
    steps=schedule()
    nt=0
    out=[]
    for c in range(64):
        x=apply(tower["to"],c)
        a,b=x&7,x>>3
        rc=sum((parity(l&a)&parity(r&b))<<i for i,(l,r) in enumerate(raw))
        n3=m8(a,a)^m8(a,b)^m8(5,m8(b,b))
        w=n3
        for u,v in swaps:
            w=w^(u^v) if w in (u,v) else w
        assert w==inv[n3]
        live=x|(w<<6)|(rc<<9)
        for (u,v,z),mat,discard in steps:
            assert len(mat)<=19 and rank(mat)==len(mat) and not ((u|v)&z)
            if parity(u&live)&parity(v&live):
                live^=z
            live=apply(mat,live)
            keep=len(mat)-len(discard)
            # All possible HMR outcomes, unit by unit, using raw controls.
            for j,m in enumerate(discard):
                assert ((live>>(keep+j))&1)==parity(rc&m)
                nt+=1
            live&=(1<<keep)-1
        assert live&511==x|(w<<6)
        ti=apply(tower["fr"],live>>9)
        assert tensor(terms6,c,ti)==int(c!=0) and (c or not ti)
        assert live>>9==m8(a^b,w)|(m8(b,w)<<3)
        # Payment for the final three-bit mask uses a nonlinear sign on
        # the remaining two wires instead of the third transposition.
        z=w
        for u,v in swaps[:2]:
            z=z^(u^v) if z in (u,v) else z
        z=apply(to,z)
        correct=int((z>>1)==(apply(to,x0)>>1))
        assert z^correct==apply(to,n3)
        for mask in range(8):
            assert parity(mask&z)^(correct&(mask&1))==parity(mask&apply(to,n3))
        out.append(ti)
    return np.array(out,dtype=np.int32),dict(inputs=64,raw_mask_coefficients=nt,
       w_mask_checks=64*8,inverse_mask_coefficients=64*6,peak_inverse_with_input=19)

def tower12(scope):
    # #76 tower_inverse.quadratic_basis(12), modulus 0x43 over the base.
    root=int(np.flatnonzero((power(X,6)^X^1)==0)[0])
    h=int(np.flatnonzero((CONJ^X)==1)[0])
    cols=[int(power(root,i)) for i in range(6)]
    cols+=[rawmul(h,c) for c in cols]
    basis=np.array([lin(cols,x) for x in range(4096)],dtype=np.int32)
    to=np.argsort(basis).astype(np.int32)
    assert np.array_equal(basis[to],X)
    delta=int(to[rawmul(h,h)^h])
    assert delta<64 and np.all(to[NC]<64)
    return to,basis,delta

def kernels(rows):
    scope,t24,t12,t6,path_sha=get_tensors()
    ti,meta=table_small(scope,t6)
    to,fr,delta=tower12(scope)
    m6=scope["mul64"]
    for a in range(64):
        for b in range(64):
            assert tensor(t6,a,b)==m6(a,b)
    # Force all 4096 values of n, including zero, by d=(sqrt(n),0),
    # and add general non-base inputs. The target a is arbitrary at d!=0.
    rng=np.random.default_rng(763940)
    size=8192
    d=rng.integers(0,1<<24,size,dtype=np.int32)
    d[:4096]=power(X,2048)
    a=rng.integers(0,1<<24,size,dtype=np.int32)
    a[d==0]=0
    lo=d&4095
    hi=d>>12
    dd,aa=toplanes(d,24),toplanes(a,24)
    conj=[u^v for u,v in zip(dd[:12],dd[12:])]+dd[12:]
    y=accumulate(t24,conj,aa,[0]*24)
    nl=mul(lo,lo)^mul(2048,mul(hi,hi))
    n=accumulate(t12,dd[:12],dd[12:],toplanes(nl,12))
    nn=fromplanes(n,size)
    assert np.array_equal(nn[:4096],X)
    conjn=toplanes(CONJ[nn],12)
    scaled=[]
    for half in (y[:12],y[12:]):
        scaled+=accumulate(t12,half,conjn,[0]*12)
    q=to[nn]
    low,high=q&63,q>>6
    mtab=np.array([[m6(i,j) for j in range(64)] for i in range(64)],dtype=np.int32)
    norm_linear=mtab[low,low]^mtab[delta,mtab[high,high]]
    child=accumulate(t6,toplanes(low,6),toplanes(high,6),toplanes(norm_linear,6))
    c=fromplanes(child,size)
    assert np.array_equal(c,to[NC[nn]])
    inverse=toplanes(ti[c],6)
    p=[]
    for half in (scaled[:12],scaled[12:]):
        words=toplanes(to[fromplanes(half,size)],12)
        z=[]
        for part in (words[:6],words[6:]):
            new=accumulate(t6,part,inverse,[0]*6)
            # HMR(part), CZ repayment with new and still-live C.
            assert accumulate(t6,new,child,[0]*6)==part
            z+=new
        p+=toplanes(fr[fromplanes(z,size)],12)
    # HMR(dd*aa transformed), HMR(n), HMR(c), HMR(n rebuilt) signs.
    assert accumulate(t24,p,dd,[0]*24)==aa
    rebuilt=accumulate(t12,dd[:12],dd[12:],toplanes(nl,12))
    assert rebuilt==n
    for j in (0,12):
        assert accumulate(t12,p[j:j+12],rebuilt,[0]*12)==y[j:j+12]
    assert np.array_equal(to[NC[fromplanes(rebuilt,size)]],c)
    assert not np.any(fromplanes(p,size)[d==0])
    assert not np.any(ti[c[d==0]])
    # Execute every native point as a 42-gate dirty XOR, independently
    # compare the phase sandwich with the canonical field identity.
    checks=zero_cases=0
    for i,r,t,k in rows:
        H,U,M,w=grid(r,k)
        ntest=256
        u=rng.integers(0,4096,(2,ntest),dtype=np.int32)
        D=rng.integers(0,4096,(r+1,ntest),dtype=np.int32)
        D[:,0]=0
        mask=rng.integers(0,4096,(2,ntest),dtype=np.int32)
        h=D[-1]
        V=np.zeros(ntest,dtype=np.int32)
        W=V.copy()
        dirty=[]
        for b in range(r):
            left=eval_at(u,b)
            right=eval_at(D,b)
            old=rng.integers(0,4096,ntest,dtype=np.int32)
            before=toplanes(old,12)
            after=accumulate(t12,toplanes(left,12),toplanes(right,12),before)
            assert accumulate(t12,toplanes(left,12),toplanes(right,12),after)==before
            new=fromplanes(after,ntest)
            assert np.array_equal(old^new,mul(left,right))
            V^=mul(w[b],right)
            W^=mul(b,mul(w[b],right))
            dirty.append((old,new))
            checks+=ntest
        B=W^V^h
        n=mul(M,mul(B,B^V)^mul(k,mul(V,V)))
        s=np.zeros(ntest,dtype=np.int32)
        A0,A1=mask
        for b,(old,new) in enumerate(dirty):
            coeff=mul(mul(M,w[b]),mul(A0,W^h)^mul(A1,V))
            s^=TR[mul(coeff,old)]^TR[mul(coeff,new)]
        q0,q1=u
        sqv=mul(V,V)
        common=mul(B,B)^mul(k,sqv)^sqv
        s^=TR[mul(mul(A0,M),mul(q0,common)^mul(q1,mul(W,W)))]
        s^=TR[mul(mul(A1,M),mul(q1,common)^mul(q0,sqv))]
        want=TR[mul(n,mul(A0,q0)^mul(A1,q1))]
        zero_cases+=int(np.sum(s!=want))
        # Optional 42-CCX isolated repair of the half payment alone.
        tmp=accumulate(t12,toplanes(q1,12),toplanes(h,12),[0]*12)
        assert tmp==toplanes(mul(q1,h),12)  # all HMR coefficients of tmp
        s^=TR[mul(mul(M,fromplanes(tmp,ntest)),mul(A0,W)^mul(A1,V))]
        assert np.array_equal(s,want)
    assert zero_cases
    return dict(summary=dict(closure_rows=size,distinct_n=4096,dirty_points_and_inverse=checks,
        sampled_point_signs=len(rows)*ntest,negative_control_phase_flips=zero_cases,
        value_errors=0,phase_errors_after_repair=0),inverse=meta,
        binary_basis_checks=dict(K=24*24,F=12*12,GF64=64*64),tensor_source=path_sha,
        multipliers=[len(t24),len(t12),len(t6)],delta6=delta)
