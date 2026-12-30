# SPDX-License-Identifier: Apache-2.0
"""A complete nearest-grid negative control when the continuous admission gate fails."""
from cpu_slot90 import acquire
acquire()
import os,sys,json
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from physics import Raw,HERE,np,angles,words,decode,layout,tensor,savejson,digest,Checks,unpack
from endgame import LogCPU,SimpleNamespace
import states
def run(name):
    root=HERE/'runs'/name
    rep=json.loads((root/'continuous/report.json').read_text())
    folder=root/'continuous'/rep['state']
    assert digest(folder/'state.json')==rep['sha256']
    z=states.read(folder)
    u,w,e=z['u'],z['w'],z['edges']
    q=words(angles(u,e))
    tie=layout(*w.shape[:2])
    raw=Raw()
    raw.dual()
    y=tensor(decode(q,e),w,tie)
    o,_=raw.offsets(y,w,steps=2200)
    one=words(angles(np.linalg.eigh(raw.base-unpack(o.ravel()@y))[1].T,e))
    log=LogCPU(root/'screen')
    with Checks(log) as checks:
        eng=SimpleNamespace(raw=raw,tie=tie,edges=e,log=log,checks=checks)
        rec=checks.trial(eng,'direct',q,w,one,o)
        rec['provisional_one_body']=True
        savejson(checks.path/'direct'/'dfthc_math.json',rec)
        savejson(log.path/'report.json',dict(status='screen only',parent_sha256=rep['sha256'],best=rec))
    assert 'torch' not in sys.modules
if __name__=='__main__':run(*sys.argv[1:])
