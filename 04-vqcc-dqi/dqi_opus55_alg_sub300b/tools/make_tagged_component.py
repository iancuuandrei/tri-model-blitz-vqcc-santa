# SPDX-License-Identifier: Apache-2.0
"""Derive component_tag.py from the QV2 build's (entry-generated, runtime-patched) component.py.

The QV2 kit (Matt Liston, Apache-2.0, on Syed Asad Ali's v12 decoder) patches confluent_ext.py and endnode.py on disk
at run time; those edits are not idempotent.  We copy the post-build code directory (whose files already carry the
edits), drop the three file-patch calls, and wrap the decoder's stage emitters with INFO_TAG markers.  INFO_TAG has no
effect on simulation, so the tagged circuit has the gates of full.kmb plus markers (analysis only).

usage: make_tagged_component.py CODE_DIR
"""
import sys
from pathlib import Path

code = Path(sys.argv[1])
src = (code / 'component.py').read_text()
lines = src.split('\n')
out = []
for ln in lines:
    if ln.startswith('old_ext.write_text('):
        out.append('pass  # [tag] confluent_ext.py already carries this edit')
    elif ln.startswith('import symmetric_debts;symmetric_debts.fix('):
        out.append('import symmetric_debts  # [tag] endnode.py already carries this edit')
    elif ln.startswith("terminal_guard.patch(CODE/'endnode.py')"):
        out.append('pass  # [tag] endnode.py already carries this edit')
    else:
        out.append(ln)
src = '\n'.join(out)
assert src.count('# [tag]') == 3, src.count('# [tag]')

anchor = """elif a.mode == 'full':
    E = [b.create_classical_register(12, f"E{i}") for i in range(4095)]
    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)"""
assert src.count(anchor) == 1
tagged = """elif a.mode == 'full':
    WRAPPED = []
    def _wrap_attr(obj, name, tag):
        f = getattr(obj, name, None)
        if f is None or not callable(f):
            WRAPPED.append(('MISSING', tag)); return
        def g(*args, **kw):
            b.info_tag(f'@enter:{tag}')
            try:
                return f(*args, **kw)
            finally:
                b.info_tag(f'@exit:{tag}')
        setattr(obj, name, g); WRAPPED.append(('ok', tag))
    _ext = inst['ext']
    _wrap_attr(_ext, 'prefix', 'extract_fwd'); _wrap_attr(_ext, 'closing', 'extract_ret')
    _wrap_attr(V7, 'emit_key_prefix', 'key_fwd'); _wrap_attr(V7, 'emit_key_closing', 'key_ret')
    _wrap_attr(V7.NewOuter, 'emit_prefix', 'conversion_fwd'); _wrap_attr(V7.P.Seam, 'outer_closing_with_inverse', 'conversion_ret')
    _wrap_attr(V7.P.Finish, 'emit_prefix', 'finish_fwd'); _wrap_attr(V7.P.Finish, 'emit_closing_keep_inverse', 'finish_ret')
    _wrap_attr(V7.Adaptive, 'emit_scan', 'scan')
    try:
        import fused_crt_synthesis as _Syn
        for _nm in [n for n in dir(_Syn) if n.startswith('emit') and callable(getattr(_Syn, n))]:
            _wrap_attr(_Syn, _nm, 'syn_' + _nm)
    except Exception as _ex:
        WRAPPED.append(('syn_fail', repr(_ex)))
    try:
        import endnode as _EN
        _wrap_attr(_EN.SeqEnd, 'forward', 'endnode_fwd'); _wrap_attr(_EN.SeqEnd, 'reverse', 'endnode_ret')
    except Exception as _ex:
        WRAPPED.append(('endnode_fail', repr(_ex)))
    try:
        _T = _ext.Tail
        _wrap_attr(_T, 'gauge_prefix', 'gauge_fwd'); _wrap_attr(_T, 'gauge_return', 'gauge_ret')
    except Exception as _ex:
        WRAPPED.append(('gauge_fail', repr(_ex)))
    try:
        _wrap_attr(inst['Public'], 'emit', 'public_geometry')
    except Exception as _ex:
        WRAPPED.append(('public_fail', repr(_ex)))
    print('WRAPPED', WRAPPED, flush=True)
    E = [b.create_classical_register(12, f"E{i}") for i in range(4095)]
    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: b.info_tag(f'@stage:{m}'))"""
src = src.replace(anchor, tagged)
(code / 'component_tag.py').write_text(src)
print('wrote', code / 'component_tag.py')
