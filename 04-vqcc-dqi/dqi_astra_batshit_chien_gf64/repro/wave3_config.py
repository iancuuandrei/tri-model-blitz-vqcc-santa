# SPDX-License-Identifier: Apache-2.0
"""Configure Wave-3 polarized GF(16) + Wave-2 algebraic strikes onto a fresh stack workspace."""
from pathlib import Path
from prepare import replace, write

def apply(folder=Path('stack')):
    folder = Path(folder)
    # 1. Hook polarized_gf16_kernels.install + update phase6.calls assertion (17 -> 18) in stack/code/component.py
    comp = folder / 'code/component.py'
    s = comp.read_text()
    if 'polarized_gf16_kernels' not in s:
        s = replace(
            s,
            'phase6.install(V7)',
            'phase6.install(V7)\nimport polarized_gf16_kernels as wave3\nwave3.install(V7, CE, inst, a.out)',
        )
        s = replace(
            s,
            'fusion_core.report(a.out)',
            'fusion_core.counts.update(wave3.counts)\nfusion_core.report(a.out)',
        )
        write(comp, s)

    # 2. Strike 5a: Replace difference_cache (20 T) with inverse19.fresh19 (19 T) in norm_division.py (-1 T on dependent)
    nd = folder / 'fixed_input/runs/20261117T055000Z-dqi-takeover/read_source/norm_division.py'
    s = nd.read_text()
    old_inv = '        self.inverse=difference_cache(builder,norm)\n        builder.cx(norm,self.inverse)'
    if old_inv in s:
        s = replace(
            s,
            old_inv,
            '        from inverse19 import fresh19\n        self.inverse=fresh19(builder,norm)',
        )
        write(nd, s)

    # 3. Strike 5b: Fuse sg and Ui=sg reciprocal in SeqEnd.reverse via run_narrow.py (-35..-37 T!)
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
        # At Ui (= sg, which already holds 1/sg!), skip the second ci22(b, Ui) and reuse _mret_sg!
        old_ui_loop = """        new=f'''        if b.num_allocated_qubits + 24 > 889:
            {inv} = ci22(b, {den})
            b.swap({den}, {inv}); {den}, {inv} = {inv}, {den}
            mret = hmr_word(b, {den}); pinv(b, {inv}, mret); b.free(mret)"""
        new_ui_loop = """        if den == 'Ui':
            new=f'''        if b.num_allocated_qubits + 24 > 889:
            {inv} = {den}
            mret = _mret_sg; pinv(b, {inv}, mret); b.free(mret)"""
        # Insert clean conditional for den == 'Ui' vs den == 'T'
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
        write(rn, s)
    # 4. Strike 4: Hook source_fusion_native.patch so CE.Ext.prefix gets fused chart16 before exec()
    sfn = folder / 'fixed_input/runs/20261119T020000Z-dqi-peak/source_fusion_native.py'
    s = sfn.read_text()
    if 'patch_prefix_source' not in s:
        old_ret = "    return source.replace(line+'\\n'+old,old)"
        new_ret = "    source = source.replace(line+'\\n'+old,old)\n    import polarized_gf16_kernels as _w3\n    return _w3.patch_prefix_source(source)"
        s = replace(s, old_ret, new_ret)
        write(sfn, s)
    # Also bind _divide_two_fused16 onto CE BEFORE CE.Ext.prefix is compiled/called (in stack/code/component.py)
    comp = folder / 'code/component.py'
    s = comp.read_text()
    if '_divide_two_fused16' not in s:
        s = replace(
            s,
            'import confluent_ext as CE',
            'import confluent_ext as CE\nimport polarized_gf16_kernels as _w3_pre\nCE._divide_two_fused16 = _w3_pre.divide_two_fused_chart16',
        )
        write(comp, s)
    print("wave3_config applied cleanly to", folder)

if __name__ == '__main__':
    apply()
