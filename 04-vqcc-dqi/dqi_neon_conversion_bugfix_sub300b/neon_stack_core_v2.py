# SPDX-License-Identifier: Apache-2.0
"""Grand-Unified v2 Q = 889 clean-from-source arithmetic & surgical strike installer.

Combines ALL verified disjoint zero-extra-qubit (Q = 889) breakthroughs on top of Syed Asad Ali's
v12 DQI decoder, Matt Liston's QV2 m4, and Arena clean-source baselines:
  - C1: xform3_polarized (Polarized GF(16) R=5, m=15,13,11,9 fwd+rev, -1,056 T, 0 Q)
  - C2: fused_level0 (fwalk level i=0 fused final_cell[0] UP, -405 T post-Karatsuba, 0 Q)
  - C3: outer2x2_gf12_154 in centre_fused (16 frames, -224 T, 0 Q)
  - E1: hoist_block4_opt (-168 T) + hoist_pa (-168 T) fused (-336 T, peak 888 Q)
  - E2: early_jb186 (3 x minor62 = 186 T) + optimal ALIGNED=(7..16) cutoff (-208 T, 0 Q)
  - E3: wide a=0 zone (carry deferred past a=0 -> live=840 -> 171 + 233 = -59 T mean)
  - E4: wide a=1 inv2[1] zone (carry_erase hoisted before inv2[1] -> live=840 -> -59 T mean)
  - E5: pair24_conj_and_chart154 at a=16 forward (-44 T, peak 889 Q)
  - T1: endnode_fused_sg_ui + fresh19 in norm_division (-36..-52 T, 0 Q)
  - T2: endnode R0/R1 clean-source CCX cleanup (-4 T, 0 Q)
  - T3: fresh59 at endnode R_F1 (live=865 -> -2 T)
"""
from collections import Counter
import inspect
import json
import os
from pathlib import Path
import kickmix as km
import neon_kernels as neon
import phase_lift as lift
import phase6
import early_jb186
import grand_v2_kernels as v2

counts = Counter()
debt = {}
WIDTH = int(os.environ.get("WIDTH", 889))


def mask_word(b, w):
    m = b.alloc_bits(len(w))
    b.hmr(w, m)
    b.free(w)
    return m


def with_child(v, b, u, delta, pairs):
    z = lift.norm_paid(b, u, pairs, delta)
    if b.num_allocated_qubits + 18 <= WIDTH:
        masks, ch = neon.inverse_twelve_deferred_61(b, z, keep_child=True)
        counts["retained_wide"] += 1
    else:
        masks, ch = v.Last.inverse_twelve_keep_child(b, z)
        counts["retained_narrow"] += 1
    v.P.Arithmetic._repay_norm_source_masks(b, u, masks, delta)
    return z, ch


def install_returns(v, ce):
    import tower_inverse as t
    A = v.P.Arithmetic
    O = v.P.DirectArithmetic
    oldmulti = ce.restore_multi
    oldsingle = O.restore_with_shared_norm

    def affine(builder, source, targets=(), constant_mask=None, delta=2048):
        pairs = list(targets)
        assert pairs
        z, ch = with_child(v, builder, source, delta, pairs)
        if constant_mask is not None:
            builder.cx(source[12:], source[:12])
            for half, m in ((source[:12], constant_mask[:12]), (source[12:], constant_mask[12:])):
                t.phase_product(builder, half, z, m, t.kernel(12))
            builder.cx(source[12:], source[:12])
        lift.emit(builder, source, z, pairs, delta)
        v.Last._repay_inverse_and_child(builder, source, z, ch, delta)
        counts["affine"] += 1

    A.phase_affine_quotient = affine

    def restore(orig, b, u, targets, next_words, next_records):
        if next_words:
            return oldmulti(orig, b, u, targets, next_words, next_records)
        assert not next_records and orig is O
        delta = targets[0][1].delta
        heads = [A.emit_prefix(b, u, w, delta) for w, _ in targets]
        pending = [(w, h.old_target_mask) for (w, r), h in zip(targets, heads, strict=True)]
        z, ch = with_child(v, b, u, delta, pending)
        pairs = []
        for (w, r), h in zip(targets, heads, strict=True):
            assert id(b) == r.builder_id and not r.closed and r.source == tuple(u) and r.target == tuple(w)
            b.cz(r.old_target_mask, w)
            b.free(r.old_target_mask)
            b.cx(u[12:], u[:12])
            t.phase_product(b, u, w, km.array([*r.adjoint_masks[0], *r.adjoint_masks[1]]), A.tensor24(delta))
            b.cx(u[12:], u[:12])
            for m in r.adjoint_masks:
                b.free(m)
            if r.inverse_norm_mask is not None:
                b.cz(r.inverse_norm_mask, z)
                b.free(r.inverse_norm_mask)
            pairs.append((w, h.old_target_mask))
            r.closed = True
        lift.emit(b, u, z, pairs, delta)
        for h in heads:
            A.free_product_mask(b, h)
        v.Last._repay_inverse_and_child(b, u, z, ch, delta)
        counts["no_next_" + str(len(targets))] += 1

    ce.restore_multi = restore

    def single(builder, source, target, record, *, next_word=None, next_input_record=None):
        if next_word is not None:
            return oldsingle(builder, source, target, record, next_word=next_word, next_input_record=next_input_record)
        assert next_input_record is None
        return restore(O, builder, source, [(target, record)], [], [])

    O.restore_with_shared_norm = single


def install_scalars(f):
    from multi_qphase import emit

    def scalar(b, s, targets, reverse=False, debt_masks=None, **kw):
        if 'debt' in kw:
            debt_masks = kw.pop('debt')
        assert not kw
        key = tuple(q.id for q in s)
        if not reverse:
            if b.num_allocated_qubits + 24 <= WIDTH:
                from inverse19 import fresh59
                inv = fresh59(b, s)
                counts['inverse59'] += 1
            else:
                inv = neon.compact_inverse_twelve_61(b, s)
            pending = debt.pop(key, None)
            if pending is not None:
                b.cz(inv, pending)
                b.free(pending)
                counts["charge_paid_on_reappearance"] += 1
            old = [f["mul_keep"](b, inv, w) for w in targets]
            debt[key] = mask_word(b, inv)
            counts["scalar_prefix"] += 1
            return old
        masks = [f["mul_keep"](b, s, w) for w in targets]
        for w, m in zip(targets, debt_masks, strict=True):
            b.cz(w, m)
            b.free(m)
        emit(b, s, list(zip(targets, masks)), debt.pop(key))
        for m in masks:
            b.free(m)
        counts["scalar_return"] += 1

    f['scalar_div'] = scalar


def install_border(f):
    def pair(b, A, H, Q, U, S):
        assert len(A) == 18 and len(U) == len(S) == 17
        neon.pair70_multi_scalar(b, H, Q, list(zip(A[:-1], U, S, strict=True)))
        counts['pair70_border'] += 1

    f['_border'] = pair


def install(v, ce, inst, out):
    import compact_inverse22 as ci
    import nested_norm_inverse as nni
    import charts, mode_scan
    assert 889 <= WIDTH <= 905
    ci.compact_inverse_twelve = neon.compact_inverse_twelve_61
    assert v.P.DirectArithmetic.A.Prior is nni
    orig = nni.inverse_twelve_deferred
    assert orig.__module__ == 'nested_norm_inverse'

    def deferred(builder, source):
        if builder.num_allocated_qubits + 18 <= WIDTH:
            counts['wide_deferred'] += 1
            return neon.inverse_twelve_deferred_61(builder, source)
        counts['narrow_deferred'] += 1
        return orig(builder, source)

    nni.inverse_twelve_deferred = deferred
    f = inspect.getclosurevars(v.emit).nonlocals['run'].__globals__
    assert f['O'] is v.P.DirectArithmetic and 'jet_prefix' in f

    # Core Arena 312.345B optimizations
    install_returns(v, ce)
    install_scalars(f)
    install_border(f)
    assert ce.STAGE_B and ce.HOIST_NODES == tuple(range(2, 17))
    charts.install(out)
    if os.getenv('MODE_SCAN', '1') == '1':
        mode_scan.install(v.Adaptive)
    phase6.install(v)

    # E1..E5: Carry handoff wrapper, fused hoist_block4_opt+hoist_pa, ALIGNED=(7..16), wide a=0 & a=1, a=16 conj154, early_jb186
    v2.wrap_key_carry_handoff(v)
    v2.install_hoist_block4_opt_and_pa(v, ce, inst, counts)
    v2.install_extractor_v2(ce, counts)
    pair_file = Path(out) / "fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json"
    early_jb186.install(ce, pair_file, counts)

    # C1 + C2 + C3: Polarized GF(16) R=5 xform3 (-1,056 T) + fused level-0 (-405 T) + outer2x2_154 (-224 T)
    v2.install_unified_converter(f, v, ce, counts)

    # Cyclic symmetry relabeling (0 T, eliminates deterministic zero-pivot census shots)
    if os.getenv('ENABLE_SYMMETRY', '1') == '1':
        from symmetry import install as install_symmetry
        install_symmetry(v)
        counts['symmetry_enabled'] = 1
    else:
        counts['symmetry_enabled'] = 0

    print("neon_stack_core_v2 installed (ALL GRAND-UNIFIED V2 STRIKES ACTIVE!), WIDTH =", WIDTH, flush=True)


def assert_settled(out):
    assert not debt, debt.keys()
    assert counts['scalar_prefix'] == 3 and counts['scalar_return'] == 2 and counts['charge_paid_on_reappearance'] == 1, counts
    (out / 'scalar_handoffs.json').write_text(json.dumps(dict(counts), indent=2))


def report(out):
    assert_settled(out)
    assert counts['pair70_border'] == 2, counts
    assert counts['centre_outer2x2_154'] == 16, counts
    assert counts['fwalk_level0_fwd_fused'] == 1 and counts['fwalk_level0_return_fused'] == 1, counts
    assert counts['shared_terminal'] == 7 and counts['shared_terminal_fused0'] == 1, counts
    assert counts['xform3_saved'] == 1056, counts
    assert counts['hoist_block4_opt'] == 2 and counts['hoist_pa_x0'] == 2, counts
    assert counts['early_jb186'] == 22, counts  # 7 pairs (a<=5) + 4 pairs (a=6) x 2 dirs = 22!
    assert counts['wide_a0_def171'] == 1 and counts['wide_a0_cls233'] == 1, counts
    assert counts['wide_a1_def171'] == 1 and counts['wide_a1_cls233'] == 1, counts
    assert counts['fused_chart16_conj154'] == 1, counts
    assert lift.counts['paired_inverse_phase'] == lift.counts['norm_with_raw_phase'] == 40, lift.counts
    assert phase6.calls == 15, phase6.calls  # 17 - 2 (a=0 and a=1 inv2 handled by wide 233-T!) = 15!
    counts['phase6'] = phase6.calls
    counts.update(lift.counts)
    (out / 'fusion_counts.json').write_text(json.dumps(dict(counts), indent=2))
    print("neon_stack_core_v2 census:", dict(counts), flush=True)
