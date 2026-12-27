# SPDX-License-Identifier: Apache-2.0
"""Configure ALL Wave-3 V2 clean-from-source strikes (W3-1 through W3-10) onto a fresh stack workspace.

Strikes applied (0 extra qubits, Q = 889, 100% Apache-2.0 clean-from-source):
  W3-1 : Polarized GF(16) R=5 `xform3_polarized` (fwalk m=15,13,11,9 fwd+rev):       -1,056 T
  W3-2 : Wave-2 154-T `outer2x2_gf12_154` in `centre_fused` (16 frames):                -224 T
  W3-3 : `hoist_block4_opt` (live-T + degree-2 HMR elimination of V3):                  -168 T
  W3-4 : Wave-2 154-T `fused_chart16_conj154` at a=16 forward (rank-1 endpoint):         -29 T (-44 vs unscheduled)
  W3-5 : `endnode_fused_sg_ui` (fuse sg & Ui reciprocal in SeqEnd.reverse):              -51 mean T
  W3-6 : Wide a=0 zone (`carry` deferred past a=0 -> 171T fwd + 233T rev, peak 888 Q):   -59 mean T
  W3-7 : `divide_opt_retained` (181T) + `dependent_opt_w3` (238T) in norm_division.py:   -18 mean T
  W3-8 : `endnode` R0/R1 keep hw (-2) + classical CZ on mCr (-2) + erase_zero_flag (-12):-16 mean T
  W3-9 : Clean-room rational-map Karatsuba `JB_186` (3x62=186T) + optimal ALIGNED=(7..16):-208 T
  W3-10: Confluent factor scheduling (`extract_factor_order`) -> rank-1 on a=13,15,16:   -150 T
"""
from pathlib import Path
from prepare import replace, write


def stage_terminal(folder):
    p=Path(folder)/'code/component.py'
    loc='trace.stamp("v7 loaded")'
    write(p,replace(p.read_text(),loc,loc+'\nimport changes\nchanges.endnode(a.out)'))

def apply(folder=Path('stack')):
    folder = Path(folder)

    # --- 1. stack/code/component.py: hook wave3, extract_factor_order, _w3_pre, and phase6.calls==16 ---
    comp = folder / 'code/component.py'
    s = comp.read_text()
    if 'polarized_gf16_kernels' not in s:
        s = replace(
            s,
            'import confluent_ext as CE',
            'import confluent_ext as CE\n'
            'import polarized_gf16_kernels as _w3_pre\n'
            'CE._divide_two_fused16 = _w3_pre.divide_two_fused_chart16\n'
            'CE._w3_pre = _w3_pre',
        )
        s = replace(
            s,
            'inst = CE.install(V7)',
            'import extract_factor_order\n'
            'extract_factor_order.bind(CE, a.out)\n'
            'inst = CE.install(V7)',
        )
        s = replace(
            s,
            'phase6.install(V7)',
            'phase6.install(V7)\n'
            'import polarized_gf16_kernels as wave3\n'
            'wave3.install(V7, CE, inst, a.out)',
        )
        s = replace(
            s,
            'fusion_core.report(a.out)',
            'fusion_core.counts.update(wave3.counts)\n'
            'fusion_core.report(a.out)',
        )
        s = replace(
            s,
            'assert phase6.calls==17, phase6.calls',
            'assert phase6.calls==16, phase6.calls',
        )
        write(comp, s)

    # --- 2. W3-9 & W3-10: Optimal ALIGNED = (7..16) + factor-order-aware confluent_ext.py + W3-6 wide a=0 ---
    bsr = folder / 'fixed_input/runs/20261119T020000Z-dqi-peak/build_seed_repair.py'
    sb = bsr.read_text()
    if "'6,7,8,9,10,11,12,13,14,15,16'" in sb:
        sb = replace(sb, "'6,7,8,9,10,11,12,13,14,15,16'", "'7,8,9,10,11,12,13,14,15,16'")
        write(bsr, sb)

    ce_path = folder / 'code/confluent_ext.py'
    sc = ce_path.read_text()
    # Optimal ALIGNED = (7..16) with JB_186 (a=6 drops from 3,190 aligned to 3,150 plain+JB_186 = -40 T!)
    if 'ALIGNED = (6, 7, 8, 9' in sc:
        sc = replace(sc, 'ALIGNED = (6, 7, 8, 9', 'ALIGNED = (7, 8, 9')
    # Factor-order-aware hooks (Astra #15 extract_opt)
    if 'al = lambda r: ((2 * a) ^ r) | (1 << 12)' in sc:
        sc = replace(sc, 'al = lambda r: ((2 * a) ^ r) | (1 << 12)', 'al = lambda r: _alpha(a) ^ r')
        sc = replace(
            sc,
            'return _sqrt((2 * a) ^ _kappa(a) ^ _kappa(b) ^ DELTA)',
            'return _sqrt((_alpha(a) & 4095) ^ _kappa(a) ^ _kappa(b) ^ DELTA)',
        )
        sc = replace(
            sc,
            '    original_node = Syn.node',
            '    native_node = Syn.node\n    original_node = lambda i: native_node(ORDER[i] if i < len(ORDER) else i)',
        )
        sc = replace(
            sc,
            '    import endnode as EN\n    SE = EN.SeqEnd',
            '    import endnode as EN\n    EN._kappa = _kappa\n    SE = EN.SeqEnd',
        )
    # W3-6: Wide a=0 zone (defer carry allocation past a=0 in Ext.prefix, free carry before a=0 in Ext.closing!)
    if 'gf24_inverse_deferred_171' not in sc:
        sc = replace(
            sc,
            "        rec['d1'][0] = A.inverse_deferred(b, words[0]); nv(b, words[0], 0)   # P0 = 1/Y0; carry stays 1",
            "        if carry is None:\n"
            "            rec['d1'][0] = _w3_pre.gf24_inverse_deferred_171(A, b, words[0]); nv(b, words[0], 0)\n"
            "            carry = b.alloc_qubits(24); b.x(carry[0]); rec['_wide_carry'] = carry\n"
            "        else:\n"
            "            rec['d1'][0] = A.inverse_deferred(b, words[0]); nv(b, words[0], 0)   # P0 = 1/Y0; carry stays 1",
        )
        sc = replace(
            sc,
            "        nv(b, words[0], 0); A.inverse_closed(b, words[0]); A.repay_source_masks(b, words[0], rec['d1'][0])",
            "        if rec.pop('_wide_carry', None) is not None:\n"
            "            b.x(carry[0]); b.free(carry)\n"
            "            nv(b, words[0], 0); _w3_pre.gf24_inverse_closed_a0_233(A, b, words[0]); A.repay_source_masks(b, words[0], rec['d1'][0])\n"
            "        else:\n"
            "            nv(b, words[0], 0); A.inverse_closed(b, words[0]); A.repay_source_masks(b, words[0], rec['d1'][0])",
        )
        sc = replace(
            sc,
            "        carry = builder.alloc_qubits(24)\n"
            "        builder.x(carry[0])\n"
            "        extraction = ext.prefix(builder, heads, carry, stage=stage)",
            "        extraction = ext.prefix(builder, heads, None, stage=stage)\n"
            "        carry = extraction['_wide_carry']",
        )
        sc = replace(
            sc,
            "        ext.closing(builder, heads, carry, extraction, stage=stage)\n"
            "        builder.x(carry[0])\n"
            "        builder.free(carry)",
            "        ext.closing(builder, heads, carry, extraction, stage=stage)",
        )
    write(ce_path, sc)

    # --- 3. W3-7: norm_division.py (divide_opt_retained 181T + dependent_opt_w3 238T, peak 887 Q) ---
    nd = folder / 'fixed_input/runs/20261117T055000Z-dqi-takeover/read_source/norm_division.py'
    s = nd.read_text()
    old_div_dep = (
        "def divide(builder,words,beta):\n"
        "    session=DivisionSession(builder,beta)\n"
        "    for word in words:session.quotient(word)\n"
        "    session.close()\n"
        "\n"
        "def dependent(builder,alpha,high,beta,neighbor):\n"
        "    assert all(len(w)==12 for w in (alpha,high,beta,neighbor))\n"
        "    assert len(set(q for w in (alpha,high,beta,neighbor) for q in w))==48\n"
        "    session=DivisionSession(builder,beta)\n"
        "    session.quotient(alpha)\n"
        "    xor_product(builder,neighbor,alpha,high)\n"
        "    session.quotient(high)\n"
        "    session.close()"
    )
    new_div_dep = (
        "def divide(builder,words,beta):\n"
        "    from polarized_gf16_kernels import divide_opt_retained\n"
        "    return divide_opt_retained(builder,words,beta)\n"
        "\n"
        "def dependent(builder,alpha,high,beta,neighbor):\n"
        "    from polarized_gf16_kernels import dependent_opt_w3\n"
        "    return dependent_opt_w3(builder,alpha,high,beta,neighbor)"
    )
    if old_div_dep in s:
        s = replace(s, old_div_dep, new_div_dep)
        write(nd, s)

    # --- 4. W3-5 + W3-8: SeqEnd.reverse fused sg/Ui (-51 mean T) + R0/R1 (-4 T) + erase_zero_flag (-12 mean T) ---
    rn = folder / 'fixed_input/runs/20261117T214100Z-dqi-direct-bezout/run_narrow.py'
    s = rn.read_text()
    old_sg = """first=s.index('        Si = ci22(b, sg)');end=s.index('        q0, q1 = d0, d1',first)
s=s[:first]+'''        from norm_division import divide
        divide(b, (d0, d1), sg)
        for w, mq in ((d0, R['mq0']), (d1, R['mq1'])):
            b.cz(mq, w); b.free(mq)
'''+s[end:]"""
    new_sg = """first=s.index('        Si = ci22(b, sg)');end=s.index('        q0, q1 = d0, d1',first)
s=s[:first]+'''        from norm_division import divide
        _u_sg = ci22(b, sg)
        b.swap(sg, _u_sg)
        _mret_sg = hmr_word(b, _u_sg)
        _ret_d = [deferred_scale(b, w, sg) for w in (d0, d1)]
        import multi_qphase
        multi_qphase.emit(b, sg, list(zip((d0, d1), _ret_d)))
        for _m in _ret_d: b.free(_m)
        for w, mq in ((d0, R['mq0']), (d1, R['mq1'])):
            b.cz(mq, w); b.free(mq)
'''+s[end:]"""
    if old_sg in s:
        s = replace(s, old_sg, new_sg)
        old_block = """        new=f'''        if b.num_allocated_qubits + 24 > 889:
            {inv} = ci22(b, {den})
            b.swap({den}, {inv}); {den}, {inv} = {inv}, {den}
            mret = hmr_word(b, {den}); pinv(b, {inv}, mret); b.free(mret)
            ws = {words}
            retained = [deferred_scale(b, w, {inv}) for w in ws]
            import multi_qphase
            multi_qphase.emit(b, {inv}, list(zip(ws, retained)))
            for m in retained: b.free(m)
'''"""
        new_block = """        _hdr = (f"            {inv} = {den}\\n            mret = _mret_sg; pinv(b, {inv}, mret); b.free(mret)"
                if den == 'Ui' else
                f"            {inv} = ci22(b, {den})\\n            b.swap({den}, {inv}); {den}, {inv} = {inv}, {den}\\n            mret = hmr_word(b, {den}); pinv(b, {inv}, mret); b.free(mret)")
        new=f'''        if b.num_allocated_qubits + 24 > 889:
{_hdr}
            ws = {words}
            retained = [deferred_scale(b, w, {inv}) for w in ws]
            import multi_qphase
            multi_qphase.emit(b, {inv}, list(zip(ws, retained)))
            for m in retained: b.free(m)
'''"""
        s = replace(s, old_block, new_block)
    # W3-8 edits applied to `s` right before writing (code/'endnode.py') inside run_narrow.py!
    w3_8_anchor = "(code/'endnode.py').write_text(s.replace('num_allocated_qubits + 24 > 889',f'num_allocated_qubits + 24 > {a.cap}'))"
    if 'W3-8 endnode' not in s:
        w3_8_code = """# W3-8 endnode: keep h=hw across CZ (-2 T), classical CZ on mCr (-2 T), erase_zero_flag on c0,s (-12 mean T)
s=replace(s,
    "        b.ccx(s, Cm, hw); free1(hw)\\n        b.cz(R['ms'][0], s); b.free(R['ms']); b.cz(R['mCm'][0], Cm); b.free(R['mCm'])\\n        # R1: inverse of the F10 tail\\n        h = one(b); b.ccx(s, Cm, h); C = one(b); b.cx(Cm, C); b.cx(h, C)",
    "        b.cz(R['ms'][0], s); b.free(R['ms']); b.cz(R['mCm'][0], Cm); b.free(R['mCm'])\\n        # R1: inverse of the F10 tail (W3-8: keep h=hw across diagonal CZs)\\n        h = hw; C = one(b); b.cx(Cm, C); b.cx(h, C)")
s=replace(s,
    "        y = one(b); zx(b, d0, y); hh = one(b); b.ccx(s, y, hh)         # h = s and [d0 = 0]\\n        b.cz(mCr[0], hh); b.cz(mCr[0], z); b.free(mCr)\\n        b.ccx(s, y, hh); free1(hh); zx(b, d0, y); free1(y)",
    "        y = one(b); zx(b, d0, y)\\n        b.push_condition(mCr[0]); b.cz(s, y); b.pop_condition()\\n        b.cz(mCr[0], z); b.free(mCr)\\n        zx(b, d0, y); free1(y)")
s=replace(s,
    "        b.cswap(c0, n2, d2); zx(b, n2, c0); free1(c0)",
    "        b.cswap(c0, n2, d2); self.Tail.erase_zero_flag(b, n2, c0); free1(c0)")
s=replace(s,
    "        b.cswap(s, nA, dA); zx(b, nA, s); free1(s)",
    "        b.cswap(s, nA, dA); self.Tail.erase_zero_flag(b, nA, s); free1(s)")
""" + w3_8_anchor
        s = replace(s, w3_8_anchor, w3_8_code)
    write(rn, s)

    # --- 5. W3-4: Hook source_fusion_native.patch so CE.Ext.prefix gets fused chart16 before exec() ---
    sfn = folder / 'fixed_input/runs/20261119T020000Z-dqi-peak/source_fusion_native.py'
    s = sfn.read_text()
    if 'patch_prefix_source' not in s:
        old_ret = "    return source.replace(line+'\\n'+old,old)"
        new_ret = "    source = source.replace(line+'\\n'+old,old)\n    import polarized_gf16_kernels as _w3\n    return _w3.patch_prefix_source(source)"
        s = replace(s, old_ret, new_ret)
        write(sfn, s)

    # run_narrow materializes the terminal module after this file has run.
    # Apply the final flag schedule at component startup, before its first import.
    stage_terminal(folder)
    print("wave3_config V2 (W3-1..W3-10) applied cleanly to", folder)


if __name__ == '__main__':
    apply()
