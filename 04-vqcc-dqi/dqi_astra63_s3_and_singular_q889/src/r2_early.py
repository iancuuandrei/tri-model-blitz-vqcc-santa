# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Candidate short-pivot macro for #49. Imports are delayed until circuit generation.
Uses the #47 source's existing quotient and tensor APIs and the regular pivot contract.
"""
def short_pivot(ex,heads,carry,a,rec,reverse=False):
    import confluent_ext as ce
    import kickmix as km
    from tower_inverse import phase_product
    from field_tensor import accumulate_product
    from polarized_gf16_kernels import jb186_terms_for_pair
    assert a in (1,2)
    b=ex.b;A=ex.A;F=ce.F
    i=2*a-1
    C,R=heads[i:i+2]
    p=heads[0]
    q0=ce._kappa(0)^ce._kappa(a)
    q1=ce._kappa(1)^ce._kappa(a)
    nv=ex.RQ.node_view
    tensor=A.tensor24(2048)
    def scale(w,x):ex.RQ.public_scale(b,w,x)
    def invscale(w,x):scale(w,F.invert(x))
    def const(w,x):
        for j in range(12):
            if x>>j&1:b.x(w[j])
    def mask(w):
        result=b.alloc_bits(len(w));b.hmr(w,result)
        return result
    def product(h,x,z):
        nv(b,h,a);A.product(b,h,x,z);nv(b,h,a)
    def pay(h,x,m):
        nv(b,h,a);phase_product(b,h,x,m,tensor);nv(b,h,a)
    def joint(j,x,out):
        h=heads[2*j]
        entries=jb186_terms_for_pair(ce._kappa(j)^ce._kappa(a),ex.g0(a,j))
        accumulate_product(b,h,x,km.array([*out,*R]),entries)
    def shift():
        ex.sqrt12(C[12:]);b.cx(C[12:],R[:12]);ex.sq12(C[12:])
    if not reverse:
        ex.plain_query(p,C,carry,0,a,False)
        if a==2:
            ex.plain_query(heads[1],C,carry,1,a,False)
            ex.plain_query(heads[2],C,carry,1,a,False)
        rec['d1'][a],rec['d2'][a]=ce.flip_payment.forward(ex.Original,b,C,carry,R)
        b.swap(C,carry)
        # C=d/n, R=raw/n, carry=1/n. Its phase is reconstructed below.
        mG=mask(carry)
        if a==1:
            for j in range(12):
                if q0>>j&1:
                    b.push_condition(mG[j]);b.neg();b.pop_condition()
            pay(p,C,mG)
            ex.b_term(p,C,R,ex.g0(a,0));invscale(R,q0)
        else:
            V=carry
            X=b.alloc_qubits(24)
            invscale(R,q0);const(V,q1);joint(1,C,V)
            b.cx(C,X);scale(X,q1);product(heads[1],V,X)
            ex.a_term(heads[1],V,R);scale(R,q0)
            ex.b_term(p,X,R,ex.g0(a,0))
            invscale(R,F.mul(q0,q1))
            scale(V,q0);b.cz(mG,V);invscale(V,q0);pay(p,X,mG)
            # Uncompute X and V after their contributions have been used.
            scale(C,q1);b.cx(C,X);invscale(C,q1)
            mX=mask(X);pay(heads[1],V,mX);b.free(mX);b.free(X)
            const(V,q1);mV=mask(V);pay(heads[2],C,mV);b.free(mV)
        b.free(mG)
        nv(b,C,a);shift()
        # The released carry funds the original wide second inverse.
        b.free(carry)
        rec['inv2'][a]=ce._w3_pre.gf24_inverse_deferred_169(A,b,R)
        carry=b.alloc_qubits(24);b.x(carry[0])
        rec['_wide_carry']=carry
        ex.lin(b,R,ex.R_ksq);nv(b,R,a)
        return carry
    nv(b,R,a);ex.lin(b,R,ex.R_ksqrt)
    b.x(carry[0]);b.free(carry)
    ce._w3_pre.gf24_inverse_closed_231(A,b,R)
    carry=b.alloc_qubits(24)
    A.repay_source_masks(b,R,rec['inv2'][a])
    shift();nv(b,C,a)
    if a==1:
        scale(R,q0);const(carry,q0);joint(0,C,carry)
    else:
        scale(R,q1)
        V=b.alloc_qubits(24)
        const(V,q1);joint(1,C,V)
        scale(C,q1);product(heads[1],V,C)
        ex.a_term(heads[1],V,R);scale(R,q0)
        scale(V,q0);b.cx(V,carry);joint(0,C,carry)
        mV=mask(V);b.cz(mV,carry);pay(p,C,mV);b.free(mV);b.free(V)
    # carry=G, C=G*Y, R=G*raw. First old-target payment waits for d.
    tok=rec['d1'][a]
    oldg=A.inverse_deferred(b,carry)
    assert tuple(C)==tok.old_source.source and set(C).isdisjoint(carry)
    b.swap(C,carry)
    A.repay_source_masks(b,C,tok.old_source)
    b.swap(C,carry)
    hy=A.emit_prefix(b,carry,C);hr=A.emit_prefix(b,carry,R)
    A.repay_product_input(b,R,tok.old_second)
    A.phase_affine_quotient(b,carry,[(C,hy.old_target_mask),(R,hr.old_target_mask)],A.source_mask(oldg))
    A.free_source_masks(b,oldg)
    A.free_product_mask(b,hy);A.free_product_mask(b,hr)
    if a==1:
        A.repay_product_input(b,C,tok.old_first)
        scale(carry,q0);const(carry,1)
        m=mask(carry);pay(p,C,m);b.free(m)
    else:
        scale(carry,q1);m=mask(carry)
        n1=b.alloc_qubits(24);const(n1,1);product(p,C,n1);invscale(n1,q0)
        b.cx(C,carry);product(heads[1],n1,carry);invscale(carry,q1)
        A.repay_product_input(b,carry,tok.old_first)
        b.cz(m,n1);pay(heads[2],carry,m);b.free(m)
        scale(carry,q1);b.cx(C,carry)
        m=mask(carry);pay(heads[1],n1,m);b.free(m)
        scale(n1,q0);const(n1,1)
        m=mask(n1);pay(p,C,m);b.free(m);b.free(n1)
    b.x(carry[0])
    return carry

def sequential(b,O,s,a,U,V):
    """The two old forward mask payments remain at the two original call sites."""
    import npclose
    from tower_inverse import phase_product
    assert b.num_allocated_qubits<=865
    A=O.A
    mu0=O._adjoint_consume(b,s,U,2048)
    inv=O._inverse_norm(b,s,2048)
    old=O._consume_halves(b,inv,U)
    im=b.alloc_bits(12);b.hmr(inv,im);b.free(inv)
    phase_product(b,s,U,mu0,A.tensor24(2048));b.free(mu0)
    A.product(b,a,U,V,2048)
    # npclose pays the new V mask as s*v. Only the two external payments remain.
    blank=b.alloc_bits(24);b.bit_store(blank,False)
    r=A.make_record(b,blank)
    m=npclose._body(A,b,s,V,r,earlier=(U,old,im))
    b.free(m);r.closed=True

