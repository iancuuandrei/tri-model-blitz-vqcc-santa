# SPDX-License-Identifier: Apache-2.0
"""Source-level DQI substitutions for the native m4 arithmetic scope.

Original builder Syed Asad Ali. See NOTICE for credits and provenance.
All products emitted through these methods pass through the native builder.
"""
from collections import Counter
import inspect
import json
import os
from pathlib import Path
import kickmix as km
import neon_kernels as neon
import phase_lift as lift

counts=Counter()
debt={}
WIDTH=int(os.environ.get("WIDTH",889))


def mask_word(b,w):
    m=b.alloc_bits(len(w))
    b.hmr(w,m)
    b.free(w)
    return m


def with_child(v,b,u,delta,pairs):
    z=lift.norm_paid(b,u,pairs,delta)
    if b.num_allocated_qubits+18<=WIDTH:
        masks,ch=neon.inverse_twelve_deferred_61(b,z,keep_child=True)
        counts["retained_wide"]+=1
    else:
        masks,ch=v.Last.inverse_twelve_keep_child(b,z)
        counts["retained_narrow"]+=1
    v.P.Arithmetic._repay_norm_source_masks(b,u,masks,delta)
    return z,ch


def install_returns(v,ce):
    """Use the same child as both the reciprocal builder and the phase witness."""
    import tower_inverse as t
    A=v.P.Arithmetic
    O=v.P.DirectArithmetic
    oldmulti=ce.restore_multi
    oldsingle=O.restore_with_shared_norm
    def affine(builder,source,targets=(),constant_mask=None,delta=2048):
        pairs=list(targets)
        assert pairs or constant_mask is not None
        assert pairs
        z,ch=with_child(v,builder,source,delta,pairs)
        if constant_mask is not None:
            builder.cx(source[12:],source[:12])
            for half,m in ((source[:12],constant_mask[:12]),(source[12:],constant_mask[12:])):
                t.phase_product(builder,half,z,m,t.kernel(12))
            builder.cx(source[12:],source[:12])
        if pairs:
            lift.emit(builder,source,z,pairs,delta)
        v.Last._repay_inverse_and_child(builder,source,z,ch,delta)
        counts["affine"]+=1
    A.phase_affine_quotient=affine
    def restore(orig,b,u,targets,next_words,next_records):
        if next_words:return oldmulti(orig,b,u,targets,next_words,next_records)
        assert not next_records and orig is O
        delta=targets[0][1].delta
        heads=[A.emit_prefix(b,u,w,delta) for w,_ in targets]
        pending=[(w,h.old_target_mask) for (w,r),h in zip(targets,heads,strict=True)]
        z,ch=with_child(v,b,u,delta,pending)
        pairs=[]
        for (w,r),h in zip(targets,heads,strict=True):
            assert id(b)==r.builder_id and not r.closed and r.source==tuple(u) and r.target==tuple(w)
            b.cz(r.old_target_mask,w)
            b.free(r.old_target_mask)
            b.cx(u[12:],u[:12])
            t.phase_product(b,u,w,km.array([*r.adjoint_masks[0],*r.adjoint_masks[1]]),A.tensor24(delta))
            b.cx(u[12:],u[:12])
            for m in r.adjoint_masks:b.free(m)
            if r.inverse_norm_mask is not None:
                b.cz(r.inverse_norm_mask,z)
                b.free(r.inverse_norm_mask)
            pairs.append((w,h.old_target_mask))
            r.closed=True
        lift.emit(b,u,z,pairs,delta)
        for h in heads:A.free_product_mask(b,h)
        v.Last._repay_inverse_and_child(b,u,z,ch,delta)
        counts["no_next_"+str(len(targets))]+=1
    ce.restore_multi=restore
    def single(builder,source,target,record,*,next_word=None,next_input_record=None):
        if next_word is not None:
            return oldsingle(builder,source,target,record,next_word=next_word,next_input_record=next_input_record)
        assert next_input_record is None
        return restore(O,builder,source,[(target,record)],[],[])
    O.restore_with_shared_norm=single


def install_scalars(f):
    """Store inverse masks by source lifetime, independent of global call numbers."""
    from multi_qphase import emit
    def scalar(b,s,targets,reverse=False,debt_masks=None,**kw):
        if 'debt' in kw:debt_masks=kw.pop('debt')
        assert not kw
        key=tuple(q.id for q in s)
        if not reverse:
            if b.num_allocated_qubits+24<=WIDTH:
                from inverse19 import fresh59
                inv=fresh59(b,s)
                counts['inverse59']+=1
            else:
                inv=neon.compact_inverse_twelve_61(b,s)
            # The same leading coefficient appears again between the two traversals.
            pending=debt.pop(key,None)
            if pending is not None:
                b.cz(inv,pending)
                b.free(pending)
                counts["charge_paid_on_reappearance"]+=1
            old=[f["mul_keep"](b,inv,w) for w in targets]
            debt[key]=mask_word(b,inv)
            counts["scalar_prefix"]+=1
            return old
        masks=[f["mul_keep"](b,s,w) for w in targets]
        for w,m in zip(targets,debt_masks,strict=True):
            b.cz(w,m)
            b.free(m)
        # One phase covers all old scaled words and the pending inverse mask,
        # including a separate guard for the all-zero classical masks.
        emit(b,s,list(zip(targets,masks)),debt.pop(key))
        for m in masks:b.free(m)
        counts["scalar_return"]+=1
    f['scalar_div']=scalar


def install_border(f):
    def pair(b,A,H,Q,U,S):
        assert len(A)==18 and len(U)==len(S)==17
        neon.pair70_multi_scalar(b,H,Q,list(zip(A[:-1],U,S,strict=True)))
        counts['pair70_border']+=1
    f['_border']=pair


def install(v,ce,inst,out):
    import compact_inverse22 as ci
    import nested_norm_inverse as nni
    assert 889<=WIDTH<=905
    ci.compact_inverse_twelve=neon.compact_inverse_twelve_61
    assert v.P.DirectArithmetic.A.Prior is nni
    orig=nni.inverse_twelve_deferred
    assert orig.__module__=='nested_norm_inverse'
    def deferred(builder,source):
        if builder.num_allocated_qubits+18<=WIDTH:
            counts['wide_deferred']+=1
            return neon.inverse_twelve_deferred_61(builder,source)
        counts['narrow_deferred']+=1
        if builder.num_allocated_qubits+13==WIDTH:
            from lift64 import inverse12
            counts['transformed_place']+=1
            return inverse12(builder,source)
        return orig(builder,source)
    nni.inverse_twelve_deferred=deferred
    f=inspect.getclosurevars(v.emit).nonlocals['run'].__globals__
    assert f['O'] is v.P.DirectArithmetic and 'jet_prefix' in f
    install_returns(v,ce)
    install_scalars(f)
    install_border(f)
    from symmetry import install as install_symmetry
    install_symmetry(v)
    # Defer converter-specific customization until the compiler actually emits it.
    def add_passes(fun):
        def run(*a,**kw):
            nonlocal configured
            if not configured:
                import converter
                converter.install(f,v,ce,counts)
                configured=True
            return fun(*a,**kw)
        return run
    configured=False
    f['final_cells']=add_passes(f['final_cells'])
    print("fusion installed",WIDTH,flush=True)


def assert_settled(out):
    assert not debt,debt.keys()
    assert counts['scalar_prefix']==3 and counts['scalar_return']==2 and counts['charge_paid_on_reappearance']==1,counts
    (out/'scalar_handoffs.json').write_text(json.dumps(dict(counts),indent=2))


def report(out):
    assert_settled(out)
    assert counts['pair70_border']==2
    assert lift.counts['paired_inverse_phase']==lift.counts['norm_with_raw_phase']==40-counts['stream220']
    counts.update(lift.counts)
    (out/'fusion_counts.json').write_text(json.dumps(dict(counts),indent=2))
    print("fusion census",dict(counts),flush=True)
