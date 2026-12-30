# SPDX-License-Identifier: Apache-2.0
"""Compile the 889-qubit rewrite of the credited v12 source through the project DQI wrapper."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

parser=argparse.ArgumentParser();parser.add_argument('--src',type=Path);parser.add_argument('--official',type=Path);parser.add_argument('--out',type=Path)
parser.add_argument('--profile-gauge',action='store_true');parser.add_argument('--real-gauge');parser.add_argument('--consume-units',action='store_true');parser.add_argument('--fuse-phase',action='store_true')
parser.add_argument('--cap',type=int,choices=[878,884,888,889],default=889)
a=parser.parse_args();here=Path(__file__).resolve().parent;code=a.out/'code';previous=here.parent/'20261117T055000Z-dqi-takeover'
for src,name in [(here/'converter_hook.py','converter_hook.py'),(previous/'multi_qphase.py','multi_qphase.py'),(previous/'read_source/norm_division.py','norm_division.py')]:shutil.copy(src,code/name)
shutil.copy(here/'gauge_select.py',code/'gauge_select.py')

def replace(s,old,new):
    if s.count(old)!=1:raise ValueError(f'Expected a single generator site: {old!r}')
    return s.replace(old,new)

ext=code/'confluent_ext.py';s=ext.read_text()
s=replace(s,'Ep = self.b.alloc_qubits(1)[0]; z = self.b.alloc_qubits(1)[0]\n        self.zero(head_word, z); self.b.ccx(E, z, Ep); self.pay(mE, Ep)',
          'z = self.b.alloc_qubits(1)[0]\n        self.zero(head_word, z); Ep = self.b.alloc_qubits(1)[0]; self.b.ccx(E, z, Ep); self.pay(mE, Ep)')
ext.write_text(s)

s=(previous/'endnode.py').read_text()
# Each original denominator stays live for its caller. The 18-helper session
# postpones only a needed returned reciprocal until the target words are scaled.
first=s.index('        Si = ci22(b, sg)');end=s.index('        q0, q1 = d0, d1',first)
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
'''+s[end:]
first=s.index('        u = ci22(b, Ui)');end=s.index('        b.swap(Ui, u)',first)
s=s[:first]+'''        if b.num_allocated_qubits + 24 > 889:
            divide(b, (v2, w2), Ui)
            for w, md in ((v2, R['md2']), (w2, R['me2'])):
                b.cz(md, w); b.free(md)
            u = ci22(b, Ui)
        else:
'''+''.join('    '+line for line in s[first:end].splitlines(True))+s[end:]
first=s.index('        U = ci22(b, T)');end=s.index('        b.swap(T, U)',first)
s=s[:first]+'''        if b.num_allocated_qubits + 24 > 889:
            divide(b, (a, bw, S68, S69), T)
            U = ci22(b, T)
        else:
'''+''.join('    '+line for line in s[first:end].splitlines(True))+s[end:]
first=s.index('        Li = ci22(b, lam)');end=s.index('        return (S66, lam, S67), out',first)
s=s[:first]+'''        if b.num_allocated_qubits + 24 > 889:
            divide(b, (S66, S67), lam)
            for w, mA in zip((S66, S67), R['mA']):
                b.cz(mA, w); b.free(mA)
        else:
'''+''.join('    '+line for line in s[first:end].splitlines(True))+s[end:]
if a.consume_units:
    for firstline,endreference,den,inv,words,prior in [
        ('        if b.num_allocated_qubits + 24 > 889:\n            divide(b, (v2, w2), Ui)','        n2, d2, e2 = u, v2, w2','Ui','u','(v2, w2)',"(R['md2'], R['me2'])"),
        ('        if b.num_allocated_qubits + 24 > 889:\n            divide(b, (a, bw, S68, S69), T)','        nA, dA, eA = U, a, bw','T','U','(a, bw, S68, S69)',None)]:
        start=s.index(firstline);end=s.index(endreference,start);old=s[start:end];body=old.split('        else:\n',1)[1]
        switch=body.index('        b.swap(');original=body[:switch]+''.join('    '+line for line in body[switch:].splitlines(True))
        _hdr = (f"            {inv} = {den}\n            mret = _mret_sg; pinv(b, {inv}, mret); b.free(mret)"
                if den == 'Ui' else
                f"            {inv} = ci22(b, {den})\n            b.swap({den}, {inv}); {den}, {inv} = {inv}, {den}\n            mret = hmr_word(b, {den}); pinv(b, {inv}, mret); b.free(mret)")
        new=f'''        if b.num_allocated_qubits + 24 > 889:
{_hdr}
            ws = {words}
            retained = [deferred_scale(b, w, {inv}) for w in ws]
            import multi_qphase
            multi_qphase.emit(b, {inv}, list(zip(ws, retained)))
            for m in retained: b.free(m)
'''
        if prior:new+=f'            for w, m in zip(ws, {prior}): b.cz(m, w); b.free(m)\n'
        s=s[:start]+new+'        else:\n'+original+s[end:]
if a.fuse_phase:
    if not a.consume_units:raise ValueError('fusing retained masks requires consuming the reciprocal first')
    phasefile=code/'multi_qphase.py';f=phasefile.read_text()
    f=replace(f,'def emit(builder,factor,targets):','def emit(builder,factor,targets,inverse_mask=None):')
    f=replace(f,' seen=classical_word(builder,1)',' extra=None\n if inverse_mask is not None:\n  extra=classical_word(builder);xor_linear(builder,inverse_mask,extra,polynomial)\n seen=classical_word(builder,1)')
    f=replace(f,'  phase_inverse_trace_twelve(builder,factor,x)','  if extra is not None:builder.cx(extra,x)\n  phase_inverse_trace_twelve(builder,factor,x)\n  if extra is not None:builder.cx(extra,x)')
    f=replace(f,' builder.free(seen)',' if extra is not None:\n  from phase_inverse12 import phase_inverse_twelve_polynomial\n  builder.x(seen);builder.push_condition(seen[0]);phase_inverse_twelve_polynomial(builder,factor,inverse_mask);builder.pop_condition();builder.free(extra);builder.free(inverse_mask)\n builder.free(seen)')
    phasefile.write_text(f)
    s=replace(s,'mU = hmr_word(b, U); pinv(b, T, mU); b.free(mU)','mU = hmr_word(b, U)')
    s=replace(s,'multi_qphase.emit(b, T, list(zip(scaled_words, scaled_masks)))','multi_qphase.emit(b, T, list(zip(scaled_words, scaled_masks)), mU)')
    for name in ('u','U'):
        s=replace(s,f'pinv(b, {name}, mret); b.free(mret)',f'pass  # old inverse mask folded into the joint {name} quotient phase')
        s=replace(s,f'multi_qphase.emit(b, {name}, list(zip(ws, retained)))',f'multi_qphase.emit(b, {name}, list(zip(ws, retained)), mret)')
# W3-8 endnode: keep h=hw across CZ (-2 T), classical CZ on mCr (-2 T), erase_zero_flag on c0,s (-12 mean T)
s=replace(s,
    "        b.ccx(s, Cm, hw); free1(hw)\n        b.cz(R['ms'][0], s); b.free(R['ms']); b.cz(R['mCm'][0], Cm); b.free(R['mCm'])\n        # R1: inverse of the F10 tail\n        h = one(b); b.ccx(s, Cm, h); C = one(b); b.cx(Cm, C); b.cx(h, C)",
    "        b.cz(R['ms'][0], s); b.free(R['ms']); b.cz(R['mCm'][0], Cm); b.free(R['mCm'])\n        # R1: inverse of the F10 tail (W3-8: keep h=hw across diagonal CZs)\n        h = hw; C = one(b); b.cx(Cm, C); b.cx(h, C)")
s=replace(s,
    "        y = one(b); zx(b, d0, y); hh = one(b); b.ccx(s, y, hh)         # h = s and [d0 = 0]\n        b.cz(mCr[0], hh); b.cz(mCr[0], z); b.free(mCr)\n        b.ccx(s, y, hh); free1(hh); zx(b, d0, y); free1(y)",
    "        y = one(b); zx(b, d0, y)\n        b.push_condition(mCr[0]); b.cz(s, y); b.pop_condition()\n        b.cz(mCr[0], z); b.free(mCr)\n        zx(b, d0, y); free1(y)")
s=replace(s,
    "        b.cswap(c0, n2, d2); zx(b, n2, c0); free1(c0)",
    "        b.cswap(c0, n2, d2); self.Tail.erase_zero_flag(b, n2, c0); free1(c0)")
s=replace(s,
    "        b.cswap(s, nA, dA); zx(b, nA, s); free1(s)",
    "        b.cswap(s, nA, dA); self.Tail.erase_zero_flag(b, nA, s); free1(s)")
(code/'endnode.py').write_text(s.replace('num_allocated_qubits + 24 > 889',f'num_allocated_qubits + 24 > {a.cap}'))
component=code/'component.py';s=component.read_text()
needle="import nopark; nopark.apply(); a.mode = 'full'; a.maxq = 890"
checks='assert NewWindow.WINDOWS == {17,14} and NewWindow.TRANSPOSE_WINDOWS == {17,14}'
chosen='assert sorted(NewWindow.WINDOWS)==[11,14,17] and sorted(NewWindow.TRANSPOSE_WINDOWS)==[14,17]'
hook=f"""a.mode = 'full'; a.maxq = {a.cap}
    import inspect, converter_hook
    print('NARROW_CONVERTER',converter_hook.install(11, False),flush=True)
    checks = inspect.getsource(V7.assert_bindings)
    assert checks.count({checks!r})==1
    exec(compile(checks.replace({checks!r}, {chosen!r}), '<narrow_converter_bindings>', 'exec'), V7.__dict__)
    V7.assert_bindings()"""
if a.profile_gauge or a.real_gauge is not None:
    selected=[] if a.profile_gauge else [int(x) for x in a.real_gauge.split(',') if x]
    hook+=f"\n    import gauge_select; gauge_select.install({selected!r},a.out/'gauge_profile.json')"
    if a.profile_gauge:hook+='\n    a.maxq=890'
component.write_text(replace(s,needle,hook));builder=code/'build_np.py';s=builder.read_text();builder.write_text(replace(s,'extra=[], max_hops=0)\ndel occ, idle','extra=[], max_hops=8)\ndel occ, idle'))
if a.profile_gauge:
    raise SystemExit(subprocess.call([sys.executable,'-I','-B',str(component),'--src',str(a.src),'--official',str(a.official),'--out',str(a.out),'fullnp']))
raise SystemExit(subprocess.call([sys.executable,'-I','-B',str(builder),'--src',str(a.src),'--official',str(a.official),'--out',str(a.out)]))
