# SPDX-License-Identifier: Apache-2.0
"""Configure a freshly prepared clean-source m4 workspace for Grand-Unified v2 (Q = 889)."""
from pathlib import Path
import sys
import prepare

home = Path(__file__).resolve().parent
folder = home / sys.argv[1]
assert folder.parent == home

# 1. Wire neon_stack_core_v2 into code/component.py (aliased as fusion_core for scalar_events!)
src = folder / 'code/component.py'
text = src.read_text()
text = prepare.replace(text, 'trace.finish_cache()', 'trace.stamp("v7 loaded")')
text = prepare.replace(
    text,
    'b = trace.Meter(km.CircuitBuilder(), a.out); b.set_max_qubits(a.maxq)',
    """trace.finish_cache()
import neon_stack_core_v2 as fusion_core
sys.modules["fusion_core"] = fusion_core
fusion_core.install(V7, CE, inst, a.out)
b = trace.Meter(km.CircuitBuilder(), a.out); b.set_max_qubits(int(os.getenv('WIDTH','889')))""",
)
text = prepare.replace(
    text,
    'b.complete()',
    """b.complete()
fusion_core.report(a.out)""",
)
prepare.write(src, text)

# 2. Replace m4 call-number tracker with semantic scalar_events
hook = folder / 'fixed_input/runs/20261118T032100Z-dqi-outer-splice/build_held_handoffs.py'
prepare.write(
    hook,
    prepare.replace(
        hook.read_text(),
        'import atexit,held_scalar_handoffs;atexit.register(held_scalar_handoffs.install',
        'import atexit,scalar_events;atexit.register(scalar_events.install',
    ),
)

# 3. Patch phase_lift into emit_pairwalk.py restore_divide
walk = folder / 'fixed_input/runs/20261118T033800Z-dqi-block-source/emit_pairwalk.py'
wtxt = walk.read_text()
if 'import phase_lift as lift' not in wtxt:
    wtxt = prepare.replace(
        wtxt,
        '    ni=O._inverse_norm(b,s,2048);adjs=',
        """    import phase_lift as lift
    pays=[(w,h.old_target_mask) for (w,r),h in zip(rets,heads)]
    ni=lift.norm_paid(b,s,pays,2048)
    inverse_debts=O.Prior.inverse_twelve_deferred(b,ni)
    ar._repay_norm_source_masks(b,s,inverse_debts,2048)
    adjs=""",
    )
    wtxt = prepare.replace(
        wtxt,
        'CE.quotient_phase_multi(O,b,s,ni,[(w,head.old_target_mask) for (w,r),head in zip(rets,heads)],2048)',
        'lift.emit(b,s,ni,pays,2048)',
    )
    prepare.write(walk, wtxt)

# 4. T1b: Patch fresh19 into fixed_input/.../norm_division.py (-1 T on dependent!)
nd = folder / 'fixed_input/runs/20261117T055000Z-dqi-takeover/read_source/norm_division.py'
nd_txt = nd.read_text()
old_inv = '        self.inverse=difference_cache(builder,norm)\n        builder.cx(norm,self.inverse)'
nd_txt = prepare.replace(
    nd_txt,
    old_inv,
    '        from inverse19 import fresh19\n        self.inverse=fresh19(builder,norm)',
)
prepare.write(nd, nd_txt)

# 5. T1a + T3: Patch run_narrow.py (endnode_fused_sg_ui -35 T + fresh59 at R_F1 -2 T!)
rn = folder / 'fixed_input/runs/20261117T214100Z-dqi-direct-bezout/run_narrow.py'
rns = rn.read_text()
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
rns = prepare.replace(rns, old_sg, new_sg)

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
rns = prepare.replace(rns, old_block, new_block)

# T3: Upgrade R_F1 else branch (live = 865 -> 865 + 24 = 889!) to fresh59 (-2 T!)
old_write_en = "(code/'endnode.py').write_text(s.replace('num_allocated_qubits + 24 > 889',f'num_allocated_qubits + 24 > {a.cap}'))"
new_write_en = "s=s.replace('            Li = ci22(b, lam)', '            from inverse19 import fresh59\\n            Li = fresh59(b, lam)')\n" + old_write_en
rns = prepare.replace(rns, old_write_en, new_write_en)
prepare.write(rn, rns)

# 6. T2: Patch R0/R1 clean-source CCX cleanup into fixed_input/.../endnode.py (-4 T, -1 q!)
en_src = folder / 'fixed_input/runs/20261117T055000Z-dqi-takeover/endnode.py'
es = en_src.read_text()
old_hw = """        b.ccx(s, Cm, hw); free1(hw)
        b.cz(R['ms'][0], s); b.free(R['ms']); b.cz(R['mCm'][0], Cm); b.free(R['mCm'])
        # R1: inverse of the F10 tail
        h = one(b); b.ccx(s, Cm, h); C = one(b); b.cx(Cm, C); b.cx(h, C)"""
new_hw = """        b.cz(R['ms'][0], s); b.free(R['ms']); b.cz(R['mCm'][0], Cm); b.free(R['mCm'])
        # R1: inverse of the F10 tail (keep h = hw across diagonal CZs -> -2 T!)
        h = hw; C = one(b); b.cx(Cm, C); b.cx(h, C)"""
es = prepare.replace(es, old_hw, new_hw)

old_hh = """        y = one(b); zx(b, d0, y); hh = one(b); b.ccx(s, y, hh)         # h = s and [d0 = 0]
        b.cz(mCr[0], hh); b.cz(mCr[0], z); b.free(mCr)
        b.ccx(s, y, hh); free1(hh); zx(b, d0, y); free1(y)"""
new_hh = """        y = one(b); zx(b, d0, y)                                       # classical-ctrl CZ (-2 T, -1 q!)
        b.push_condition(mCr[0]); b.cz(s, y); b.pop_condition()
        b.cz(mCr[0], z); b.free(mCr)
        zx(b, d0, y); free1(y)"""
es = prepare.replace(es, old_hh, new_hh)
prepare.write(en_src, es)

# 7. Enable --free-norm-pay in run.py
rp = folder / 'run.py'
rtxt = rp.read_text()
if '--free-norm-pay' not in rtxt:
    rtxt = prepare.replace(rtxt, '--norm-pay --first-tail', '--norm-pay --free-norm-pay --first-tail')
    prepare.write(rp, rtxt)

print('Configured Grand-Unified v2 cleanly in', folder)
