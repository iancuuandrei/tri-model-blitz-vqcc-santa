# SPDX-License-Identifier: Apache-2.0
"""Protect the mixed #111 pair, reoptimize free one-body words and fit offsets jointly."""
from common import *
limit(151)
from cpu_l12 import anneal,check
import recover as re
import coupled as co
from table import audit,export
file=ROOT.parent/'chem_v9_111_gpu_15x95_deepfollowers_and_24x63'/'exports'/'15_95_29_F02_L12_fit_one20_2_1.npz'
assert sha(file)=='73300d2370edfc62fb30b8b94d20f4675c339a415df42b6a7c6613affe5f6c0f'
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and os.environ['COUPLED_GPU']=='0'
with np.load(file) as s:
    q,e,w=s['angle_words'],s['tree_edges'],s['W']
    o=s['H2_I']-w.sum(1)
x=re.rawmodel(e)
locked=np.arange(75)>=55
for i,eta in enumerate((1.15e-6,1.67e-6,2.4e-6)):
    H=x.base-full(o.ravel()@co.tensor(co.decode(q[N:],e),w))
    q[:N],v=anneal(q[:N],e,H,locked,1350+i,130)
    w,o,st=co.fit(x,q,w,o,325,27.,eta,.01968)
    check(q,{14:16})
    assert audit(q)['M16'][12]==20
    m=re.screen(x,q,e,w,o)
    path=export(f'pair111_fit{i}',q,e,w,o)
    log('endpoint',name=path.stem,src=sha(file),sha256=sha(path),**m)
    if m['lambda_eff']<46.94 and max(m['e1_mHa'],m['e2_mHa'])<19.96:break
