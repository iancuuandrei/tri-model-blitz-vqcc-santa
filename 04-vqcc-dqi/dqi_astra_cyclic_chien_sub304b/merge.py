from pathlib import Path
import shutil
root=Path("src")
a=Path("study0")
b=next(Path("study1").glob("*/sota_strike/*"))
c=Path("study2")
def sub(text,q,r,n=1):
    assert text.count(q)==n,(q,text.count(q));return text.replace(q,r)
def update(p,text):
    (root/p).write_text(text,encoding="utf-8",newline="\n")
def read(p):return p.read_text(encoding="utf-8")
for p in ('compact.py','trace_plan.py','trace_scan.py','test_trace_scan.py','spectral.cpp','optimized.hpp'):
    shutil.copyfile(c/p,root/p)
for p in ('apply_jet.py',):
    shutil.copyfile(b/p,root/p)
shutil.copyfile(Path("study1/NOTICE"),root/"notices/blitz.NOTICE")
shutil.copyfile(c/"NOTICE",root/"notices/trace.NOTICE")
update('NOTICE',read(a/'NOTICE')+"""
Cyclic Chien integration and scheduling. Apache License 2.0.
The combined level-zero converter, terminal hoisting and node-one
scheduling are adapted from the polarized DQI decoder (Arena Neon #12
and Blitz #1). The trace chart, comparator compaction and spectral
reference are from Astra #10. See notices/blitz.NOTICE and
notices/trace.NOTICE for upstream attribution. The scheduled scan,
proofs, build integration and qualification records are local work.
""")
update('audit_calls.py',sub(read(a/'audit_calls.py'),"'converter':312","'converter':273"))
s=read(b/'grand_v2_kernels.py')
g=read(b/'fused_converter.py')
h=read(b/'hoist_pa.py')
w=s[:s.index('from functools')] + '''
import kickmix as km
import converter as conv_mod
from tower_inverse import phase_product,kernel,rows_from_columns
from polarized_gf16_kernels import xform3_polarized
F12=km.GF2Field(12)
''' + h[h.index('F = km.GF2Field'):h.index('def install')] + g[g.index('def restore_divide_fused0'):g.index('def install')] + '''
def install_fused(f, counts):
''' + s[s.index('    # C1 + C2: Unified'):s.index('# E3 + E4: WIDE')]
w=sub(w,"f, counts)","f)",2) if w.count('f, counts)')==2 else w.replace(', False, f, counts)',', False, f)').replace(', True, f, counts)',', True, f)')
w=w.replace("from polarized_gf16_kernels import xform3_polarized","from polarized_gf16_kernels import xform3_polarized").replace('hoist_pa.compute_c_pa','compute_c_pa')
w=w.replace('self, words, carry, reverse):\n        F = CE.F','self, words, carry, reverse):\n        assert self._pa_raw is not None\n        F = CE.F')
w=w.replace('100% clean-from-source Apache-2.0, self-contained inside dqi_neon_conversion_bugfix_sub300b/.','Selected source fragments for the fused converter and the terminal pass.')
update('blitz.py',w)
s=read(a/'polarized_gf16_kernels.py')
s=sub(s,"    install_extractor_hooks(ce)\n","""    install_extractor_hooks(ce)
    import blitz
    import stack_core
    blitz.install_fused(f,stack_core.counts)
    blitz.install_hoist_block4_opt_and_pa(v,ce,inst,stack_core.counts)
""")
update('polarized_gf16_kernels.py',s)
s=read(a/'stack/code/confluent_ext.py')
s=sub(s,"            if a == 2 and CARRY_ERASE: self.carry_erase(words, carry)\n","")
s=sub(s,"            rec['inv2'][a] = A.inverse_deferred(b, W2)",'''            if a==1 and CARRY_ERASE:
                # The carry identity involves only words 0 and 1. Free it
                # across the second inversion and hand back its new wires.
                self.carry_erase(words, carry)
                b.x(carry[0]); b.free(carry)
                rec['inv2'][a] = _w3_pre.gf24_inverse_deferred_171(A,b,W2)
                carry = b.alloc_qubits(24); b.x(carry[0])
                rec['_wide_carry'] = carry
            else:
                rec['inv2'][a] = A.inverse_deferred(b, W2)''')
s=sub(s,'            if a == 1 and CARRY_ERASE: self.carry_rebuild(words, carry)\n','')
s=sub(s,'''            from norm_zero_payment import at_inverse
            with at_inverse(debts, False and a==10,True):A.inverse_closed(b,W2)''','''            if a==1 and CARRY_ERASE:
                assert debts==(None,None)
                b.x(carry[0]); b.free(carry)
                _w3_pre.gf24_inverse_closed_a0_233(A,b,W2)
                carry=b.alloc_qubits(24); b.x(carry[0])
                self.carry_rebuild(words,carry)
            else:
                from norm_zero_payment import at_inverse
                with at_inverse(debts, False and a==10,True):A.inverse_closed(b,W2)''')
update('stack/code/confluent_ext.py',s)
s=read(a/'stack/code/component.py')
s=sub(s,'from charge_trace import Audit','''import trace_scan
trace_scan.install(V7, a.out)
from charge_trace import Audit''')
s=sub(s,'assert phase6.calls==16','assert phase6.calls==15')
update('stack/code/component.py',s)
s=read(a/'stack/code/endnode.py')
s=sub(s,'            Li = ci22(b, lam)','            from inverse19 import fresh59\n            Li = fresh59(b, lam)')
update('stack/code/endnode.py',s)
s=read(a/'charge_trace.py')
s=s.replace("c.co_filename.rsplit('/',1)","c.co_filename.replace(chr(92),'/').rsplit('/',1)")
update('charge_trace.py',s)

