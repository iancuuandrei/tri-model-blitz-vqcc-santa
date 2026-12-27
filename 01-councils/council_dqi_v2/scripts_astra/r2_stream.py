"""Reference source for a 35/36-helper stream in the #47 source tree.
Imported lazily. No native build is run by any of the diagnostics.
License for reused #47 interfaces and the norm formulas is Apache-2.0.
"""
def stream_wide(b,u,pairs,constant=None,scalar=None,delta=2048,negative=False,keep_all=False):
    import kickmix as km
    from tower_inverse import (norm_columns,quadratic_basis,apply_inplace_linear as change,
            phase_product,phase_linear,kernel,erase_norm)
    from quantum_reciprocal import xor_linear
    from field_tensor import parity_pivot
    from scalar_inverse_phase import phase_inverse_six
    from reduced17 import reduced17
    from neon_kernels import emit_mixed_terms,gf64_lift_data,gf4096_lift_data
    import phase_lift as lift
    from return_pass import pairsign
    assert len(u)==24 and pairs and not negative and delta==2048
    entry=b.num_allocated_qubits
    assert b.num_free_qubits>=(36 if keep_all else 35)
    T=quadratic_basis(12);d=gf64_lift_data()
    n=lift.norm_paid(b,u,pairs,delta)
    change(b,n,T['to_tower']);a,h=n[:6],n[6:]
    r=d['raw_rank'];assert r==5
    nr=b.alloc_qubits(6+r);c=nr[:6]
    cols=norm_columns(6,T['delta'])
    for side,co in zip((a,h),cols):xor_linear(b,side,c,co)
    emit_mixed_terms(b,n,nr,d['norm_terms_r'])
    w=reduced17(b,c)
    if not keep_all:
        # Measure just c[0]. Clearing this one bit by a quadratic phase is free.
        bit=b.alloc_bits(1);b.hmr(c[0],bit[0])
        for side,co in zip((a,h),cols):phase_linear(b,side,bit,co)
        phase_product(b,a,h,bit,kernel(6))
        b.free(bit);b.free(c[:1])
    z=km.array([*nr[6:],*b.alloc_qubits(12-r)])
    change(b,z,d['M_rows'])
    for side,key in ((a,'lin_a_cols'),(h,'lin_b_cols')):xor_linear(b,side,z,d[key])
    emit_mixed_terms(b,km.array([*n,*w]),z,d['pair_terms'])
    b.cx(z[6:],z[:6]);change(b,z,T['from_tower'])
    data=gf4096_lift_data();signals=km.array([*u,*z])
    for q,value in zip(u,data['lin_a_cols']+data['lin_b_cols']):
        lift.phase(b,q,pairs,value,delta)
    for l,r,k in data['pair_terms']:
        p,q,moves=lift.pivots(b,signals,l,r)
        pairsign(b,p,q,pairs,k,delta)
        for i,j in reversed(moves):b.cx(signals[i],signals[j])
    if constant is not None:
        b.cx(u[12:],u[:12])
        for side,m in ((u[:12],constant[:12]),(u[12:],constant[12:])):
            phase_product(b,side,z,m,kernel(12))
        b.cx(u[12:],u[:12])
    if scalar is not None:b.cz(scalar,z)
    # z=conj(n)*w. Settle the two masks before releasing w.
    change(b,z,T['to_tower'])
    m=b.alloc_bits(12);b.hmr(z,m);b.free(z)
    b.cx(h,a);phase_product(b,a,w,m[:6],kernel(6));b.cx(h,a)
    phase_product(b,h,w,m[6:],kernel(6));b.free(m)
    change(b,w,quadratic_basis(6)['to_tower'])
    wm=b.alloc_bits(6);b.hmr(w,wm);b.free(w)
    if not keep_all:
        bit=b.alloc_qubits(1)
        for side,co in zip((a,h),cols):xor_linear(b,side,bit,[v&1 for v in co])
        for j,mask in enumerate((1,32,16,8,4,2)):
            p=parity_pivot(b,a,mask);b.ccx(p,h[j],bit[0]);parity_pivot(b,a,mask)
        c=km.array([bit[0],*c[1:]])
    phase_inverse_six(b,c,wm);b.free(wm)
    erase_norm(b,a,h,c,T['delta']);b.free(c)
    change(b,n,T['from_tower']);erase_norm(b,u[:12],u[12:],n,delta);b.free(n)
    assert b.num_allocated_qubits==entry
