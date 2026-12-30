# SPDX-License-Identifier: Apache-2.0
"""Run additional tests in Linux from the job directory with --cpu. No torch imports."""
import ast,importlib,json,sys
from pathlib import Path
assert '--cpu' in sys.argv
m=importlib.import_module(next(Path.cwd().glob('job_04dc*.py')).stem)
m.imports(m.engine_root(None))
np=m.np
m.bind(next(m.HERE.glob('smoke/native-*/kernels.so')))
q,e,w,hi=m.load_state(m.HERE.parent/'chem_v10_a100_overnight/job04c_winners/11_127_35/candidate.npz')
class Sens:
    def call(self,op,state,*a):
        q=state[0]
        u=m.decode(q,state[1])
        g,amp=m.chart_gradient(q,state[1],u)
        return {},dict(g=g,h=amp*amp)
meta={'script_sha256':m.sha(m.SELF),'layouts':{}}
ref=next(m.HERE.parent.glob('chem_v10_143_*/official_score_matrix_v143.json'))
r=m.json_at(ref)
cost={}
for item in r['score_matrix']:
    if item['mix_id']!='car5_mix_134_7f':continue
    shape=tuple(map(int,item['shape'].split('/')))
    estimate=m.estimate(shape,r['lambda_ref'],m.arm_specs()['H1'])
    assert abs(estimate['projected_score']-item['projected_score_v143'])<.0051
    assert estimate['Q']==item['Q'] and estimate['T_nl']==item['T_nl']
    assert estimate['projected_ccx']==item['ccx_pass_v143']
    cost[m.shape_key(shape)]=estimate
assert len(cost)==9
meta['matrix_sha256']=m.sha(ref)
meta['exact_projection_checks']=cost
for name in '11_111_39 12_107_34 14_95_30 11_127_33 11_127_35 15_95_27'.split():
    print(name,m.estimate(tuple(map(int,name.split('_'))),46.94,m.arm_specs()['H1']))
def row(e1,e2):
    return {'metrics':dict(e1_mHa=e1,e2_mHa=e2,passes=max(e1,e2)<=20),'sha256':'0'}
assert m.choose([row(22,16),row(15,18),row(16,17),row(15,20.01)])==row(16,17)
assert m.choose([row(15,21),row(15,20.01),row(15,22)])==row(15,20.01)
assert m.choose([row(15,21)])==row(15,21) and m.choose([row(15,21.001)]) is None
meta['selection_tests']='pass'
src=m.SELF.read_text()
tree=ast.parse(src)
fn={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
lines=[ast.unparse(i) for i in fn['strict_gpu'].body]
start=lines.index('import torch')
assert lines[start+1:start+3]==['torch.backends.cuda.matmul.allow_tf32 = False','torch.backends.cudnn.allow_tf32 = False']
assert src.index('os.environ["TITAN_TF32"] = "0"')<src.index('import torch')
assert src.index('if args.worker and not args.cpu:strict_gpu()')<src.index('    imports(args.engine,args.official)')
meta['static_flags']=lines
for name,s in m.arm_specs().items():
    x,y=m.project((q[:91],e,w[:1,:15,:4],hi[:1,:4]),Sens(),s,False)
    layout=m.audit(x[0],s)
    print("full matching",name,m.rss(),layout)
    meta['layouts'][name]=layout
    # Exercise fixed-label discrete updates and coupled bank tags.
    t=x[0]
    alt,gain,cols=m.proposal(t,np.ones_like(t,float),np.ones_like(t,float),s,0,1.005,False)
    m.audit(alt,s)
    assert gain.shape==(len(t),len(cols))
    assert m.rss()<240000000
assert 'torch' not in sys.modules
meta['peak_rss_bytes']=m.rss()
meta['status']='PASS'
m.write_json(m.HERE/'validation.json',meta)
