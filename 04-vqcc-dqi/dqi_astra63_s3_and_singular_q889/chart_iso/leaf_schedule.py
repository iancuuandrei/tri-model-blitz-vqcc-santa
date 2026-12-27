# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""A new leaf lowering. Invoke with B before xform, A in the two-word chart."""
def leaf_div(b,f,c,e,q,d,ds,reverse,prior):
    import kickmix as km
    import stack_core as sc
    import nested_norm_inverse as nn
    import phase6
    from quantum_reciprocal import xor_linear
    from tower_inverse import phase_product,kernel,quadratic_basis
    assert len(c)==len(q)==len(ds)==2 and len(e)==12 and d==f['places'][7].d
    assert b.num_allocated_qubits==865
    M=f['M'];den_inv=M.inv(d)
    s=b.alloc_qubits(12)
    def enter():
        b.cx(q[1],q[0]);b.cx(c[1],c[0])
    def leave():
        b.cx(c[1],c[0]);b.cx(q[1],q[0])
    # s = (e + (q0+q1)(c0+c1)) / d. Do not write e.
    enter()
    b.cx(e,s)
    f['xor_product'](b,q[0],c[0],s)
    f['scaleview'](b,s,den_inv)
    leave()
    def settle(m):
        # Mask of s in the standard basis. Compute d^{-T} m classically.
        p=b.alloc_bits(12);b.bit_store(p,False)
        for i in range(12):
            col=M.mul(1<<i,den_inv)
            for j in range(12):
                if col>>j&1:b.cx(m[j],p[i])
        b.cz(p,e)
        enter()
        phase_product(b,q[0],c[0],p,kernel(12))
        leave()
        b.free(p);b.free(m)
    if not reverse:
        assert prior is None
        ma,mb=nn.inverse_twelve_deferred(b,s)
        p=b.alloc_bits(12);b.bit_store(p,False)
        xor_linear(b,km.array([*ma,*mb]),p,quadratic_basis(12)['to_tower'])
        b.free(ma);b.free(mb);settle(p)
        masks=[f['mul_keep'](b,s,w) for w in ds]
        pending=sc.mask_word(b,s)
        sc.counts['scalar_prefix']+=1
        assert b.num_allocated_qubits==865
        return masks,pending
    masks,pending=prior
    current=[f['mul_keep'](b,s,w) for w in ds]
    for w,m in zip(ds,masks,strict=True):b.cz(w,m);b.free(m)
    # The pending inverse contributes a classical unit numerator.
    phase6.phase(b,s,[(w,m,1) for w,m in zip(ds,current,strict=True)],None,inverse_mask=pending)
    for m in [*current,pending]:b.free(m)
    settle(sc.mask_word(b,s))
    sc.counts['scalar_return']+=1
    assert b.num_allocated_qubits==865
    return None
