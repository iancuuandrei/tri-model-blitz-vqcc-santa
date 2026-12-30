# SPDX-License-Identifier: Apache-2.0
import sys
sys.argv+=['--smoke','--cpu']
import job_04dc0_v10_a100_gl11_k1024_k512_sub190m as j
from pathlib import Path
import numpy as np
root=j.ROOT
bundle=next(root.parent.glob('chem_v10_146_rtx5050_r9_r8_lowA_sub243m'))
sys.path[:0]=[str(bundle),str(root.parent.parent/'data/official/verifiers')]
from chemistry import Chemistry
import coupled as co
raw=Chemistry()
co.AIM=j.AIM
base=next(root.parent.glob('chem_v10_160*'))/'chem'
with np.load(base/'base_11_127_37.npz',allow_pickle=False) as z:f=dict(z)
ed=f['tree_edges'].astype(int)
U=j.directions(f)
W=f['W'].astype(float)
o=f['H2_I']-W.sum(1)
y=j.packed(U,W)

import json,time,threading
# Exercise real spectral cold start with no trees or shape file, then the
# standard warm path with a known control checkpoint in a matching directory.
scratch=root/'smoke'/'integration'
scratch.mkdir(exist_ok=True,parents=True)
raw.M=M=np.load(bundle/'M.npy',mmap_mode='r')
tag='K512_16_79_25'
cold=scratch/'empty'
D,W,idx,trees,src=j.initialize(cold,None,tag,scratch,M,co)
assert src=='spectral_orthogonal' and j.valid_tree(trees[0]) and np.isfinite(W).all()
assert np.allclose(np.linalg.norm(D,axis=1),1)
th=j.inverse(D,trees[0])
print('cold ok',D.shape,W.shape)
# Validate the actual deserialization and merge of a continuous source.
warm=scratch/'warm'
p=warm/j.PREVIOUS[0]/tag.split('_',1)[1]/'continuous'
p.mkdir(exist_ok=True,parents=True)
j.save(p/'16_79_25.npz',U=j.physical(D,W,idx),W=W)
d2,w2,ix2,_,src2=j.initialize(cold,warm,tag,scratch,M,co)
assert src2==str(p/'16_79_25.npz') and np.allclose(abs((d2*D).sum(-1)),1)
print('warm ok')
# Test worker invocation arguments and summary/mirror on the real parent path.
j.ROOT=scratch/'queue'
j.ROOT.mkdir(exist_ok=True,parents=True)
backup=scratch/'mirror'
lock=threading.Lock()
started=[]
finished=[]
def fake_call(cmd,cwd):
    assert cmd[:5]==[sys.executable,'-B','-u',str(j.SCRIPT),'--worker']
    tag=cmd[-1]
    with lock:
        started.append(tag)
        if tag in j.WAVES[1]:assert all(x in finished for x in j.WAVES[0])
    time.sleep(.025)
    out=j.ROOT/'runs'/j.JOB/tag
    out.mkdir(exist_ok=True,parents=True)
    j.dump(out/'result.json',dict(tag=tag,status='mock'))
    with lock:finished.append(tag)
    return 0
j.subprocess.call=fake_call
j.queue(3,backup)
summary=j.ROOT/'runs'/j.JOB/'summary.json'
assert j.digest(summary)==j.digest(backup/j.JOB/'summary.json')
info=json.loads(summary.read_text())
assert len(started)==len(finished)==6 and set(started)==set(j.TASKS)
assert all(x['status']=='mock' and x['rc']==0 for x in info['tasks'].values())
assert 'torch' not in sys.modules
j.ROOT=root
j.dump(root/'integration_results.json',dict(warm_checkpoint=True,cold_spectral=True,queue_mock=True,started=started,finished=finished,memory=j.memory()))
print('integration OK',j.memory())

