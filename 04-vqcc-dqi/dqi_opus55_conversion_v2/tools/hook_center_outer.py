# SPDX-License-Identifier: Apache-2.0
"""PATCH_HOOK: fuse the converter centre's two-payload tau products (q0,q1) x (t_U,t_V) into one 154-T 2x2 outer
product (outer2x2.py) in both directions of held_phase_splice.center. Optional env FIRST_TAIL also applies
hook_first_test.py. usage: hook_center_outer.py MEMBER_DIR"""
import os, sys
from pathlib import Path
member = Path(sys.argv[1])
tools = Path(__file__).resolve().parent
p = member / 'fixed_input/runs/20261118T032100Z-dqi-outer-splice/held_phase_splice.py'
s = p.read_text()
def one(old, new):
    global s
    assert s.count(old) == 1, (old, s.count(old))
    s = s.replace(old, new)
one("""    def center(b,B,Y,frames,reverse,prior):
        f=scope;ds=[row[0]for row in Y]""",
"""    sys.path.insert(0,%r);import outer2x2 as _outer
    def _o22(b,q,hs,ds):
        # opus55 conversion_v2: p_U[k]^=q[k]*t_U and p_V[k]^=q[k]*t_V as one 2x2 outer product (154 T for 168 T)
        _outer.emit(b,q[0],q[1],ds[0],ds[1],hs[0][0],hs[1][0],hs[0][1],hs[1][1])

    def center(b,B,Y,frames,reverse,prior):
        f=scope;ds=[row[0]for row in Y]""" % str(tools))
one("""            for j,(r,q,hs,d)in enumerate(frames):
                for p,s,t in zip(hs,sig,ds):
                    f['xor_product'](b,r[1],s,t);sigma(j,q,p,s);tau(j,q,p,t)""",
"""            for j,(r,q,hs,d)in enumerate(frames):
                fused=len(frames)-j<=depth and len(hs)==2
                for p,s,t in zip(hs,sig,ds):
                    f['xor_product'](b,r[1],s,t);sigma(j,q,p,s)
                    if not fused:tau(j,q,p,t)
                if fused:_o22(b,q,hs,ds)""")
one("""        for j in reversed(range(len(frames))):
            r,q,hs,d=frames[j]
            for p,s,t in zip(hs,sig,ds):
                tau(j,q,p,t);sigma(j,q,p,s);f['xor_product'](b,r[1],s,t)""",
"""        for j in reversed(range(len(frames))):
            r,q,hs,d=frames[j]
            fused=len(frames)-j<=depth and len(hs)==2
            if fused:_o22(b,q,hs,ds)
            for p,s,t in zip(hs,sig,ds):
                if not fused:tau(j,q,p,t)
                sigma(j,q,p,s);f['xor_product'](b,r[1],s,t)""")
if 'import sys' not in s.split('\n', 20)[0:20].__str__():
    s = s.replace('from pathlib import Path\n', 'from pathlib import Path\nimport sys\n', 1)
p.write_text(s)
print('centre tau pairs fused in', p)
if os.environ.get('FIRST_TAIL'):
    import subprocess
    subprocess.run([sys.executable, str(tools / 'hook_first_test.py'), str(member)], check=True)
