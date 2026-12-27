# SPDX-License-Identifier: Apache-2.0
"""Exhaustive gate-level tests use qhdl BitSim verbatim."""
import sys,os,time,json
from pathlib import Path
from generator import ROOT,sha
os.environ['QHDL_INVSQRT_REF_CACHE']=str(ROOT/'analysis/reference.npz')
import qhdl_bitsim as B
import numpy as np
def validate(folder,m,seed=12):
    path=(ROOT/folder/f'm{m}'/'invsqrt.kmx').resolve()
    assert path.is_relative_to(ROOT)
    start=time.time()
    s=B.final_state(str(path),outcome=seed)
    data=B.contract(s)
    target,tol=B.invsqrt_reference()
    bad=np.flatnonzero(abs((s.phase_units()-target).view(np.int64)).view(np.uint64)>tol)
    data.update(n=s.n,violations=int(len(bad)),first_bad=(bad[:10]+1).tolist(),seed=seed,kmx_sha256=sha(path),seconds=time.time()-start)
    print(m,data,flush=True)
    (path.parent/f'validate_{seed}.json').write_text(json.dumps(data,indent=2))
    assert data['x_restored'] and data['scratch_clean'] and data['dirty']==0 and data['phase_ok']
if __name__=='__main__':
    for i in sys.argv[2:]:validate(sys.argv[1],int(i))
