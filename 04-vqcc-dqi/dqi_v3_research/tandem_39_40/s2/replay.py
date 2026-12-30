# SPDX-License-Identifier: Apache-2.0
"""Physical F10 word scale and all exposed HMR coefficients of the return.
The 42-T completion and the omitted-term controls are distinct experiments.
"""
from collections import Counter
import numpy as np
from field import (PRIOR,I,TR,CONJ,NC,RIPPLE,load,sha,mul,sq,norm,prod,
    append_product,divmod2,eval_at,grid)

def apply_f(n,k):
    y=np.zeros((len(n)+2,*n.shape[1:]),dtype=np.int32)
    y[:-2]^=mul(n,k)
    y[1:-1]^=n
    y[2:]^=n
    return y

def slot_coefficients(A,D,N,d,p,h,k,Hbar,M,den,check_points):
    # Contract all point products on the polynomial difference. For each
    # orientation the low two entries are in the polynomial, not theta, basis.
    r=len(D)-1
    v=mul(prod(d,Hbar,k),I[M])
    V=v[1]
    W=v[0]^h^V
    Z=mul(p[0],V)^mul(p[1],W)
    if check_points:
        m=min(10,len(h))
        before=A[:,:m]
        after=apply_f(N[:,:m],k)
        actual=np.zeros(m,dtype=np.int32)
        s=np.zeros(m,dtype=np.int32)
        t=np.zeros(m,dtype=np.int32)
        for beta in range(r):
            left=eval_at(D[:,:m],beta)
            old=eval_at(before,beta)
            new=old^mul(left,eval_at(p[:,:m],beta))
            assert np.array_equal(new,eval_at(after,beta))
            actual^=mul(old^new,den[beta])
            u=mul(left,den[beta])
            s^=u
            t^=mul(beta,u)
        assert np.array_equal(actual,Z[:m]) and np.array_equal(s,V[:m]) and np.array_equal(t,W[:m])
    # free comprises CZ phases (including the dirty point-target sandwich).
    # All products by squared linear functions of D are also quadratic.
    X=sq(v[0])^mul(k,sq(V))
    free=mul(M,np.array([mul(Z,W^h)^mul(p[0],X^sq(V))^mul(p[1],sq(W)),
                          mul(Z,V)^mul(p[1],X^sq(V))^mul(p[0],sq(V))]))
    residual=mul(mul(M,mul(p[1],h)),np.array([W,V]))
    return free,residual

def batch(rows,D0,heads,offset,check_points):
    count=Counter()
    witness=None
    trace=[]
    A,D=D0[:36],D0[36:]
    originalA,originalD=A,D
    got=[]
    zero_seen=np.zeros(A.shape[1],dtype=bool)
    prev=None
    for i,r,t,k in rows:
        H,U,M,den=grid(r,k)
        Hbar=[int(U[0]^U[1]),int(U[1])]
        assert len(A)==r+2 and len(D)==r+1
        p_old=heads[2*i:2*i+2]
        rem,pre=divmod2(originalA^append_product(originalD,p_old),k)
        assert not rem.any()
        assert np.array_equal(originalA,apply_f(pre,k)^append_product(originalD,p_old))
        originalA,originalD=originalD,pre
        a,_=divmod2(A,k)
        d,_=divmod2(D,k)
        # Exact node view (x = t+theta), and old target, half and quarter records.
        aa=np.array([a[0]^mul(t,a[1]),a[1]])
        dd=np.array([d[0]^mul(t,d[1]),d[1]])
        Y=prod(aa,[dd[0]^dd[1],dd[1]],2048)
        n=norm(dd,2048)
        assert np.array_equal(n,norm(d,k))
        zero=n==0
        assert np.array_equal(zero,~d.any(axis=0)) and not aa[:,zero].any()
        zero_seen|=zero
        scaled=mul(Y,CONJ[n])
        C=NC[n]
        ti=I[C]
        pp=mul(scaled,ti)
        p=np.array([pp[0]^mul(t,pp[1]),pp[1]])
        assert not pp[:,zero].any() and not ti[zero].any()
        assert np.array_equal(pp,mul(Y,I[n]))
        assert np.array_equal(aa,prod(pp,dd,2048))
        assert np.array_equal(scaled,mul(pp,C))
        assert np.array_equal(Y,mul(n,pp))
        assert np.array_equal(mul(C,ti),(~zero).astype(np.int32))
        # Word-level 42-T fallback. The norm is newly formed from live D.
        rebuilt=mul(dd[0],dd[1])^sq(dd[0])^mul(2048,sq(dd[1]))
        assert np.array_equal(n,rebuilt)
        assert np.array_equal(NC[rebuilt],C) and np.array_equal(mul(pp,rebuilt),Y)
        # The point schedule has access to a dirty A and a preserved D.
        rem,nextD=divmod2(A^append_product(D,p),k)
        assert not rem.any() and np.array_equal(A,apply_f(nextD,k)^append_product(D,p))
        free,missing=slot_coefficients(A,D,nextD,d,p,D[-1],k,Hbar,M,den,check_points)
        assert np.array_equal(mul(n,p),free^missing)
        # The physical #76 half masks see the theta chart.
        total=free^missing
        total[0]^=mul(t,total[1])
        assert np.array_equal(total,Y)
        failed=missing.any(axis=0)
        changed=(p!=p_old).any(axis=0)
        if i not in RIPPLE:
            assert not changed.any()
        if witness is None and failed.any():
            j=int(np.flatnonzero(failed)[0])
            witness=dict(slot=i,row=offset+j,r=r,kappa=k,t=t,D_residue=d[:,j].tolist(),
                D_lead=int(D[-1,j]),head=p[:,j].tolist(),paid=free[:,j].tolist(),
                unpaid=missing[:,j].tolist(),norm=int(n[j]))
        if prev is not None:
            # At the adjoining slot only the old D becomes A, not the old
            # denominator. Same root gives d_prev = a exactly.
            if i%2==0:
                assert np.array_equal(a,prev)
                count["same_root_edges"]+=len(zero)
            count["edges"]+=len(zero)
        prev=d
        count.update(steps=len(zero),zero=int(zero.sum()),changed=int(changed.sum()),
            nonzero_unpaid_half_coeffs=int(failed.sum()),nonzero_unpaid_C_coeffs=int((C!=0).sum()))
        trace.append((i,int(failed.sum()),int(zero.sum()),int(changed.sum())))
        if check_points:
            count["explicit_dirty_target_checks"]+=r*min(len(zero),10)
        got.append(p)
        A,D=D,nextD
    # Native end-node C class. After the class-specific carrier and the
    # nine swaps, the deferred masks see the exact archived prefixes.
    cl=(D[0]==0)&(A[0]==0)&(D[1]!=0)
    assert np.array_equal(D,originalD) and np.array_equal(A[:,~cl],originalA[:,~cl])
    carrier=np.where(cl,mul(A[1:],I[D[1]]),0)
    got.append(carrier)
    for i in RIPPLE:
        flag=~got[i+1].any(axis=0)
        got[i],got[i+2]=np.where(flag,got[i+2],got[i]),np.where(flag,got[i],got[i+2])
    assert np.array_equal(np.vstack(got[:33]),heads)
    assert np.array_equal(mul(got[33][:,cl],D[1,cl]),originalA[1:,cl])
    count["rows"]=len(cl)
    count["rows_with_zero"]=int(zero_seen.sum())
    return count,trace,witness

def replay(rows,lo,hi):
    data=np.load(PRIOR/"tmp/native.npy",mmap_mode="r")
    heads=np.load(PRIOR/"tmp/heads.npy",mmap_mode="r")
    assert data.shape==(102414,71) and heads.shape==(102414,66)
    assert sha(memoryview(data))==load(PRIOR/"receipts/native.json")["VERIFIED"]["sha256"]
    assert sha(memoryview(heads))==load(PRIOR/"receipts/fixtures.json")["VERIFIED"]["heads_hash"]
    assert 0<=lo<hi<=len(data)
    tot=Counter()
    totals=np.zeros((33,3),dtype=np.int64)
    ex=None
    for j in range(lo,hi,4096):
        end=min(j+4096,hi)
        cnt,trace,w=batch(rows,np.ascontiguousarray(data[j:end].T,dtype=np.int32),
            np.ascontiguousarray(heads[j:end].T,dtype=np.int32),j,j==lo)
        ex=ex or w
        tot.update(cnt)
        totals+=np.asarray(trace)[:,1:]
    return dict(range=[lo,hi],counts=dict(tot),negative_control=ex,by_slot_missing_zero_changed=totals.tolist(),
        input_sha256=sha(memoryview(data)),heads_sha256=sha(memoryview(heads)),
        value_or_outer_coefficient_errors=0)
