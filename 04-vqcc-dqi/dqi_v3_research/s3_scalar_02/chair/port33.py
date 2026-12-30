# SPDX-License-Identifier: Apache-2.0
"""One physical port shared by all chair experiments. No executed legacy main."""
from pathlib import Path
import sys,hashlib,json
from functools import cache
HERE=Path(__file__).resolve().parents[1]
PARENT=HERE.parent/'s3_scalar_01'
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
pins={name:h for h,name in (r.split('  ',1) for r in (PARENT/'RESEARCH.sha256').read_text(encoding='utf-8-sig').splitlines())}
assert hashfile(PARENT/'RESEARCH.sha256')=='08561c7f16960d759933c8855ae321462b889789a3985f3ddc31168b368821c5'
assert all(hashfile(PARENT/name)==h for name,h in pins.items())
sys.path.insert(0,str(PARENT/'chair'))
import scalar as old_scalar
from scalar import *
def write_result(tag,verified,**hyp):
    if '--fast' in sys.argv:return
    q=HERE/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=verified,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,**hyp))
    b=json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)
    if '--replay' in sys.argv:assert read(q)==json.loads(b)
    else:q.write_text(b+'\n',encoding='utf-8')
    print('VERIFIED',tag,digest(q),flush=True)
if __name__=='__main__':
    import inspect
    for f in (model.four.j.hold,model.four.j.axpy,model.four.j.ag.spread,g.ExactGateSim.ccx):
        print(f.__module__,inspect.getsource(f))
    print(g.__file__)
