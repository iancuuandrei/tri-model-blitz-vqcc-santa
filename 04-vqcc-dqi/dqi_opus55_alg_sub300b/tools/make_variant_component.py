# SPDX-License-Identifier: Apache-2.0
"""Derive component_var.py from the QV2 build's component.py: the same decoder (QV2 kit, Matt Liston, Apache-2.0, on
Syed Asad Ali's v12 decoder, Apache-2.0) with the converter's preimage-window placement taken from environment
variables instead of the fixed converter_hook.install(11, False):

  VAR_WINDOWS   comma list of forward window frames   (QV2: 17,14,11)
  VAR_TWINDOWS  comma list of transpose window frames (QV2: 17,14)
  VAR_MAXQ      builder width cap                      (QV2: 889)

The three on-disk source edits that component.py performs at run time are dropped because the copied code directory
already carries them (they are not idempotent).

usage: make_variant_component.py CODE_DIR
"""
import sys
from pathlib import Path

code = Path(sys.argv[1])
src = (code / 'component.py').read_text()
out = []
for ln in src.split('\n'):
    if ln.startswith('old_ext.write_text('):
        out.append('pass  # [var] confluent_ext.py already carries this edit')
    elif ln.startswith('import symmetric_debts;symmetric_debts.fix('):
        out.append('import symmetric_debts  # [var] endnode.py already carries this edit')
    elif ln.startswith("terminal_guard.patch(CODE/'endnode.py')"):
        out.append('pass  # [var] endnode.py already carries this edit')
    else:
        out.append(ln)
src = '\n'.join(out)
assert src.count('# [var]') == 3

old_hook = "    print('NARROW_CONVERTER',converter_hook.install(11, False),flush=True)"
assert src.count(old_hook) == 1
new_hook = """    import transpose14_window as _w
    _W = sorted({int(x) for x in os.environ.get('VAR_WINDOWS', '17,14,11').split(',')}, reverse=True)
    _TW = sorted({int(x) for x in os.environ.get('VAR_TWINDOWS', '17,14').split(',')}, reverse=True)
    _w.WINDOWS = set(_W); _w.TRANSPOSE_WINDOWS = set(_TW)
    print('VARIANT_CONVERTER', dict(forward_frames=_W, transpose_frames=_TW), flush=True)"""
src = src.replace(old_hook, new_hook)
old_chk = "'assert sorted(NewWindow.WINDOWS)==[11,14,17] and sorted(NewWindow.TRANSPOSE_WINDOWS)==[14,17]'"
assert src.count(old_chk) == 1
src = src.replace(old_chk, "'assert sorted(NewWindow.WINDOWS)==sorted(__import__(\\'transpose14_window\\').WINDOWS) and sorted(NewWindow.TRANSPOSE_WINDOWS)==sorted(__import__(\\'transpose14_window\\').TRANSPOSE_WINDOWS)'")
old_q = "    a.mode = 'full'; a.maxq = 889"
assert src.count(old_q) == 1
src = src.replace(old_q, "    a.mode = 'full'; a.maxq = int(os.environ.get('VAR_MAXQ', '889'))")
(code / 'component_var.py').write_text(src)
print('wrote', code / 'component_var.py')
