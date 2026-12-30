# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import importlib,os,sys,resource,subprocess,json
assert '--cpu' in sys.argv and os.environ['CUDA_VISIBLE_DEVICES']==''
m=importlib.import_module(next(Path.cwd().glob('job_04dc*_v2.py')).stem)
native=m.HERE/'linux'
if not native.exists():native.mkdir()
info=m.build(native)
nm=subprocess.check_output(['nm','-D','--defined-only',str(native/'kernels.so')],text=True)
(native/'symbols.txt').write_text(nm)
assert all(' T '+name in nm for name in info['exports']) and len(info['exports'])==8
assert info['peak_children_bytes']<=400000000
m.imports(m.engine_root(None),m.HERE.parent.parent/'data/official/verifiers')
q,e,w,hi=m.load_state(m.HERE.parent/'chem_v10_a100_overnight/job04c_winners/11_127_35/candidate.npz')
class Sens:
    def call(self,op,state,*params):
        np=m.np
        return {},dict(g=np.zeros_like(state[0],float),h=np.random.default_rng(5154).random(state[0].shape))
layouts={}
for name,s in m.arm_specs().items():
 state,detail=m.project((q[:91],e,w[:1,:15,:4],hi[:1,:4]),Sens(),s,True)
 x=state[0]
 layouts[name]=m.audit(x,s)
 g=m.np.ones_like(x,float)
 alt,gain,groups=m.proposal(x,g,g,s,0,1.005,False)
 m.audit(alt,s)
 print(name,m.rss())
assert m.rss()<=240000000 and 'torch' not in sys.modules
info.update(status='PASS',script_sha256=m.sha(m.SELF),layouts=layouts,peak_linux_bytes=m.rss(),torch=False)
m.write_json(native/'build.json',info)
print('PASS',info['exports'],info['peak_children_bytes'],m.rss())

