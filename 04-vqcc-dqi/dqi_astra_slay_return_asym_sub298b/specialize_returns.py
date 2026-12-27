# SPDX-License-Identifier: Apache-2.0
"""Build a second, independent copy with the return optimizations."""
from pathlib import Path
import shutil
def put(p,s):p.write_text(s,newline='\n')
def edit(p,old,new):
 s=p.read_text();assert s.count(old)==1,old;put(p,s.replace(old,new))
p=Path('stack_core.py')
edit(p,"assert lift.counts['paired_inverse_phase']==lift.counts['norm_with_raw_phase']==40","assert lift.counts['paired_inverse_phase']==lift.counts['norm_with_raw_phase']==40-counts['stream220']")
p=Path("stack/code/endnode.py")
shutil.copyfile(p,"baseline/endnode.py")
s=p.read_text()
a=s.index("        y = one(b); zx(b, d0, y)")
z=s.index("        from norm_division import divide",a)
s=s[:a]+"""        # The reconstructed C = z remains live until its swap. There are
        # 22 spare wires with both s and z held. Settle the two masks on c0.
"""+s[z:]
a=s.index("        Cm = one(b); zx(b, km.array([*q0, *q1]), Cm)")
z=s.index("        b.cswap(s, p1, q0)",a)
s=s[:a]+"""        b.cswap(z, p0, p1)
        mz = hmr_word(b, km.array([z]))
"""+s[z:]
s=s.replace("        mCk = hmr_word(b, km.array([Cm]))","        # Cm will be reconstructed by the two-word zero test below.")
s=s.replace("c0); b.cz(mCk[0], c0); b.free(mCk)","""c0)
        # c0 = Cm and C = (1+s) Cm. Charge the linear and quadratic phases.
        b.cz(mCr[0],c0); b.free(mCr)
        b.cz(mz[0],c0); b.ccz(mz[0],s,c0); b.free(mz)""")
s=s.replace("            zx(b, km.array([*nA, *eA]), hh); free1(hh)","            self.Tail.erase_zero_flag(b, km.array([*nA, *eA]), hh); free1(hh)")
assert "mCk" not in s and s.count("b.cswap(z, p0, p1)")==1
put(p,s)
for name in ('calls.json','stages.json','placement.json','terms_used.json','fusion_counts.json'):
 shutil.copyfile('stack/'+name,'baseline/'+name)
