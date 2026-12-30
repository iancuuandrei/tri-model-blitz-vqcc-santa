# SPDX-License-Identifier: Apache-2.0
from local154 import *
m,engine=init()
np=m.np
import runpy
runpy.run_module('py_compile',run_name='py_compile154')
import py_compile
py_compile.compile(str(v2),cfile=str(here/'job154.pyc'),doraise=True)
print('py_compile PASS')
q,e,w,hi=m.load_state(source(35))
class Fixture:
 def call(self,op,state,*a):
    x=state[0]
    g,h=m.chart_gradient(x,state[1],m.decode(x,state[1]))
    return {},dict(g=g,h=h*h)
meta=dict(script_sha256=m.sha(v2),layouts={},pricing={},price_inputs=m.PRICE_SOURCES)
for name,s in m.arm_specs().items():
 state,detail=m.project((q[:91],e,w[:1,:15,:4],hi[:1,:4]),Fixture(),s,False)
 x=state[0]
 audit=m.audit(x,s)
 print(name,peak(),audit)
 trial,gain,cols=m.proposal(x,np.ones_like(x,float),np.ones_like(x,float),s,0,1.005,False)
 m.audit(trial,s)
 if m.has_soft(s):
    assert set(int(k) for k,v in audit.items() if 'planes' in v)=={6,9,11,13}
    # Mimic a fresh one-body solve retaining the previous 76 addresses' plane tags.
    changed=x[:76].copy()
    changed[:,45:55]^=np.uint8(3)
    y=m.soft_install(changed,s,np.zeros_like(changed,float),np.ones_like(changed,float),x[:76],x[:76])
    m.audit(np.vstack([y,x[76:]]),s)
    # A broken plane across one island, preserving all internal transitions, must fail.
    bad=x.copy()
    bad[21,65:]^=np.uint8(1)
    try:m.audit(bad,s)
    except Exception as exc:assert 'bank XOR row' in str(exc)
    else:raise AssertionError('silent broken plane')
 meta['layouts'][name]=audit
for a in (1261,1294,1297,1311,1336,1340,1381,1406,1408,1419,1473,1498,1501):
 shape={1261:(15,79,27),1294:(14,87,29),1297:(11,111,39),1311:(13,95,33),1336:(20,63,22),1340:(16,79,25),1381:(15,87,27),1406:(14,95,30),1408:(12,111,35),1419:(17,79,24),1473:(11,127,35),1498:(18,79,23),1501:(15,95,27)}[a]
 meta['pricing'][str(a)]={arm:m.estimate(shape,46.94,s) for arm,s in m.arm_specs().items()}
 assert all(v['A']==a for v in meta['pricing'][str(a)].values())
ccx={k:r['projected_ccx'] for k,r in meta['pricing']['1473'].items()}
print(ccx)
assert ccx['H1']==3596 and ccx['H1_softlead_m24']==3532 and ccx['H1_softlead_m22']==3472
assert ccx['H4full']-ccx['H4full_L13']==68
assert len(meta['layouts'])==11 and 'torch' not in sys.modules and peak()<240000000
meta.update(status='PASS',peak_rss_bytes=peak(),py_compile='PASS')
m.write_json(here/'layout.json',meta)

