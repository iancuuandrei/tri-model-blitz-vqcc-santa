# SPDX-License-Identifier: Apache-2.0
# Run from the project root after generating tmp/ref.npz with lp_audit.py.
import sys
sys.path.insert(0,'.')
import os
os.environ["QHDL_INVSQRT_REF_CACHE"]=os.path.abspath("tmp/ref.npz")
from vendor import qhdl_bitsim as B
import hashlib,json,numpy as np
from pathlib import Path
for label in ['cr9n','dd9n']:
 path=Path(label)/'invsqrt.kmx'
 t=np.load('tmp/ref.npz');margin=2**63;ratio=0;bad=0;cnt=0
 ops,_,xq,nq=B.load(path)
 for i in range(0,3133452,524288):
    j=min(3133452,i+524288)
    s=B.BitSim(ops,rows=np.arange(i+1,j+1),num_qubits=nq,x_qubits=xq,outcome=7201+i,count_toffoli=True).run()
    assert s.x_restored() and s.scratch_clean() and not s.dirty
    err=abs((s.phase_units()-t['target'][i:j]).view(np.int64));tol=t['tol'][i:j]
    bad+=int(np.sum(err>tol));cnt+=s.toffoli_rows
    margin=min(margin,int((tol-err).min()));ratio=max(ratio,float((err/tol).max()))
    print(label,i,j,bad,margin,flush=True)
    del s
 report=dict(kmx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),verifier='native QHDL BitSim, per-row seeded outcomes',n=3133452,failures=bad,min_margin_units=margin,worst_ratio=ratio,mean_toffoli=cnt/3133452,restored=True,clean_scratch=True)
 assert not bad and margin==json.load(open('analysis/'+label+'.json'))['angles']['margin']
 print(report,flush=True)
 (path.parent/'native_check.json').write_text(json.dumps(report,indent=2))
