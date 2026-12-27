# SPDX-License-Identifier: Apache-2.0
"""Terminal and first-cell handoffs. Adapted from the local Arena polarized study,
grand_v2_kernels and fused_converter. This version passes pending masks explicitly.
"""
import kickmix as km
import phase_lift
from tower_inverse import rows_from_columns

def prefix_operand(ext, b, t, n, counts):
    """m(0) and the numerator at zero are already materialized for the cubic hoist."""
    s66,s67=ext.pa_raw
    from endnode import pass_constants
    import confluent_ext as ce
    F=ce.F
    _,pi,_=pass_constants(ce.SLOT_NODE,True)
    k0,k1=ce._kappa(0),ce._kappa(1)
    c=F.mul(ce._sqrt(pi[3]),F.invert(F.mul(k0,F.mul(k1,k1))))
    assert c==1470
    ext.add_scaled(b,t,s67,c)
    def scale(u):ext.lin(b,s66,rows_from_columns([F.mul(u,1<<i) for i in range(12)]))
    scale(c)
    ext.xp(b,n,s66,s67)
    scale(F.invert(c))
    counts['zero_terminal_hoist']+=1

def install_pa(v,inst):
    ext=inst['ext']
    old=v.emit_key_prefix
    restore=v.emit_key_closing
    def prefix(b,syndromes,*args,**kwargs):
        ext.pa_raw=syndromes[66:68]
        try:return old(b,syndromes,*args,**kwargs)
        finally:ext.pa_raw=None
    def closing(b,record,*args,**kwargs):
        ext.pa_raw=record['syndromes'][66:68]
        try:return restore(b,record,*args,**kwargs)
        finally:ext.pa_raw=None
    v.emit_key_prefix=prefix
    v.emit_key_closing=closing

def take_border(f):
    previous=f['_border']
    def see(b,A,H,Q,U,S):
        f['_outer_words']=(Q,H)
        previous(b,A,H,Q,U,S)
    f['_border']=see

def outer_update(f,b,h,q,r,hw,qw,rw,record,d,size,counts):
    """The first level has no parent needing unscaled numerator words.
    Enter with B*X, B*Y. Collect A*Y then A*X in a single reused temporary.
    """
    top,H=f.pop('_outer_words')
    theta=f['hroot'](0)
    f['add_pair'](b,h[1],h[0],theta)
    f['native_place'](b,[q,r,*h],d)
    trace=f['trace_row'](0,size)[0]
    masks=[]
    tmp=b.alloc_qubits(24)
    halves=[tmp[:12],tmp[12:]]
    for j in (1,0):
        f['O'].A.product(b,rw,hw[j],tmp,2048)
        if j:
            f['axpy'](b,halves[0],H,trace[0])
            f['axpy'](b,halves[1],H,trace[1]^f['M'].mul(trace[0],f['shift_to_native'](d)))
        else:
            b.cx(tmp,hw[1])
        for x,y in zip(halves,h[j],strict=True):f['xor_product'](b,top,x,y)
        f['native_place'](b,[halves,h[j]],d)
        f['add_pair'](b,halves,h[j],theta)
        f['native_place'](b,[halves,h[j]],d)
        mask=b.alloc_bits(24)
        b.hmr(tmp,mask)
        masks.append(mask)
    b.free(tmp)
    pending=f['source_return'](b,qw,rw,record)
    f['native_place'](b,[q,r,*h],d)
    f['add_pair'](b,h[1],h[0],theta)
    f['_cell0_debt']=tuple(masks)
    counts['first_cell_down']+=1
    return pending,None

def outer_reentry(f,b,s,targets,r,pending,counts):
    """Restore both B-scaled payloads. Attach their old masks to the same inverse as r."""
    previous,im=pending
    O=f['O']; A=O.A
    heads=[A.emit_prefix(b,s,w,2048) for w in targets]
    old=O._adjoint_consume(b,s,r,2048)
    pairs=[(w,h.old_target_mask) for w,h in zip(targets,heads,strict=True)]
    z=phase_lift.norm_paid(b,s,pairs,2048)
    m=O.Prior.inverse_twelve_deferred(b,z)
    A._repay_norm_source_masks(b,s,m,2048)
    b.cz(im,z); b.free(im)
    halves=O._consume_halves(b,z,r)
    phase_lift.emit(b,s,z,pairs,2048)
    for h in heads:A.free_product_mask(b,h)
    A.repay_product_input(b,r,previous)
    new=b.alloc_bits(12)
    b.hmr(z,new);b.free(z)
    counts['first_cell_up']+=1
    return O.DivisionRecord(id(b),tuple(s),tuple(r),old,halves,new,2048)

