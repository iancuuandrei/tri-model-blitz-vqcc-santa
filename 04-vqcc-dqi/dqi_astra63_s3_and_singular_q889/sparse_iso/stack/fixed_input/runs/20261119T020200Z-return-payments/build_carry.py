# SPDX-License-Identifier: Apache-2.0
"""Emit a full held DQI member with only the reciprocal orientation at original finite nodes changed."""
from pathlib import Path
import json
import os
import sys

HERE=Path(__file__).resolve().parent
W=HERE.parent/'20261118T032100Z-dqi-outer-splice'
out=Path(sys.argv[sys.argv.index('--out')+1])
(out/'worker.json').write_text(json.dumps(dict(pid=os.getpid(),affinity=sorted(os.sched_getaffinity(0)),arguments=sys.argv[1:]),indent=1)+'\n')
cut=15
if '--cut' in sys.argv:
    k=sys.argv.index('--cut')
    cut=int(sys.argv[k+1])
    del sys.argv[k:k+2]
negative='--negative-payment' in sys.argv
if negative:sys.argv.remove('--negative-payment')
relative='--relative-payment' in sys.argv
if relative:sys.argv.remove('--relative-payment')
peak='--peak-source' in sys.argv
if peak:sys.argv.remove('--peak-source')
ec=out/'code/confluent_ext.py'
raw=ec.read_text()
old='divide_two(self.Original, b, W1, carry, W2)'
rc='restore_multi(self.Original, b, W1, [(carry, rec[\'d1\'][a]), (W2, rec[\'d2\'][a])], nxt, nrec)'
assert raw.count(old)==1 and raw.count(rc)==1
raw=raw.replace(old,f'(flip_payment.forward if a<={cut} else divide_two)(self.Original, b, W1, carry, W2)')
new=f"if a<={cut}:flip_payment.reverse(self.Original, b, W1, [(carry, rec['d1'][a]), (W2, rec['d2'][a])], nxt, nrec,negative={negative!r} and a==1)\n            else:"+rc
raw=raw.replace(rc,new)
raw += f'\nsys.path.insert(0,{str(HERE)!r})\nimport carry_flip as flip_payment\n'
if relative:raw += 'import trace_payment\nflip_payment.phase_payment=trace_payment.emit\n'
if '--unconditional-scalar' in sys.argv:
    scalar=W/'held_scalar_handoffs.py'
    txt=scalar.read_text()
    anchor='        assert not waiting and sorted(charges)==sorted(origin) and (nphase,ninverse)==(49,143)'
    assert txt.count(anchor)==1
    txt=txt.replace(anchor,"        (out/'reciprocal_handoff_counts.json').write_text(json.dumps(dict(phase_calls=nphase,inverse_calls=ninverse,paid=charges,waiting=list(waiting)),indent=1)+'\\n')\n        assert not waiting and sorted(charges)==sorted(origin)\n        assert (nphase,ninverse)==(49,"+str(143+cut)+")")
    target=out/'code'/'reciprocal_scalar_handoffs.py';target.write_text(txt)
    raw+=f"import types as _types\n_rmod=_types.ModuleType('held_scalar_handoffs')\nexec(compile(open({str(target)!r}).read(),{str(target)!r},'exec'),_rmod.__dict__)\nsys.modules['held_scalar_handoffs']=_rmod\n"
ec.write_text(raw)
handoff='--unconditional-scalar' in sys.argv
driver=(HERE.parent/'20261119T020000Z-dqi-peak'/'build_peak.py') if peak else W/('build_held_handoffs.py' if handoff else 'build_held_splice.py')
body=driver.read_text()
if peak and handoff:
    before="path=W/'build_held_splice.py'"
    assert body.count(before)==1
    body=body.replace(before,"path=W/'build_held_handoffs.py'")
exec(compile(body,str(driver),'exec'),dict(__name__='__main__',__file__=str(driver)))
