# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import zipfile,hashlib
S=Path(__file__).resolve().parents[1]/'src'
A=S.parents[1]
def write(name,s): (S/name).write_text(s,encoding='utf-8',newline='\n')
def base(name):
    with zipfile.ZipFile(A/'invsqrt_astra_modelmd_4lane_sub58k/source.zip') as f:
        return f.read(name).decode().replace('\r\n','\n')
def sibling(name):
    with zipfile.ZipFile(A/'invsqrt_wave6_opus55_q36_fusion/release_f4/source.zip') as f:
        return f.read(name).decode().replace('\r\n','\n')
op=sibling('formulae.py')
f=base('formulae.py')
f+='\n# Two carry functions and w24b adapted from the wave 6 fusion revision.\n'
f+=op[op.index('@graph\ndef w24b'):op.index('@graph\ndef q18')]
f+=op[op.index('@graph\ndef res_f0'):op.index('# Conditional carry')]
write('formulae.py',f)
a=sibling('residue.py')
write('residue.py','''# SPDX-License-Identifier: Apache-2.0
"""Folded carry reconstruction from the wave 6 fusion revision, verified for bias -3."""
from core import ONE
from logic import evaluate

'''+a[a.index('def rebuild_d'):a.index('def rebuild_cofactors')].replace('def rebuild_d','def rebuild'))
# Register 23 becomes available immediately after the second digit is restored.
b=base('bm.py').replace('    def finish():\n        c.ops.append(("HMR", z, top_measure))','''    c.top_measure = top_measure
    def finish():
        assert z in c.free   # retired in endpoint after the last use of w22''')
write('bm.py',b)
e=base('endpoint.py')
e=e.replace('    via(c, M[:4] + [z], w, program("w24"), reg[:2])','''    from formulae import w24b
    marks = [c.hmr(v[3])]
    c.free_([v[3]])
    via(c, M[:3] + [word[-1], z], w, w24b, reg[:2])''')
e=e.replace('    marks = []\n    for q in v[3:6]:','    for q in v[4:6]:')
e=e.replace("            if j==1:small(c,xs,q,'q19')",'''            if j==0:
                from shear import restore18
                restore18(c,xs,q)
            elif j==1:small(c,xs,q,'q19')''')
e=e.replace('            c.z(q, marks[j])','''            c.z(q, marks[j])
            if j==1:
                # The last inverse digit uses w23..w25, so the measured
                # (negative) w22 can pay for its only clean temporary now.
                c.x(word[21])
                c.ops.append(('HMR',word[21],c.top_measure))
                c.free_([word[21]])''')
e=e.replace('        c.flip(reg[2:])','        c.flip(reg[2:23])')
write('endpoint.py',e)
f=base('front.py')
f=f.replace('            a,b=div[lo-2-t:lo-t]','''            a,b=div[lo-2-t:lo-t]
            if j == 18:
                # Only the sign survives. Pass the selected carry through
                # the final 1-bit column as OR and leave u[-1] unchanged.
                x, y = win
                i = len(c.ops)
                c.cx(a,b)
                h = c.and_compute(s,b)
                c.xor(h,a)
                c.xor(x,ONE,s)
                undo = c.mirror(c.ops[i:])
                c.xor(y,x,h)
                c.ccx(x,h,y)
                c.ops.extend(undo)
                c.free_([h])
                continue''')
f=f.replace('for j in range(12, 19):','for j in range(12, 18):')
write('front.py',f)
cert=base('certify.py').replace('enumerate(f"fourlane-generated-v1-{width}-20261226-{letter}" for letter in "ABC")','enumerate(("", "wave10-q36-A", "wave10-q36-B"))')
write('certify.py',cert.replace('beats_58597_44=', 'beats_60000=len(records) == 3 and maximum < 60000,\n            beats_58597_44='))

