# SPDX-License-Identifier: Apache-2.0
"""Drive the stock #56 branches.py with contiguous qhdl row partitions."""
import sys,os,hashlib,time,gc,json
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent
sys.path.insert(0,str(B/'kit'))
os.environ.setdefault('QHDL_SCRIPTS',str(B.parents[2]/'00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
import branches
import qhdl_bitsim as q
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def run(path):
    t0=time.perf_counter()
    data=json.loads((path/'build.json').read_text())
    kmx=path/'invsqrt.kmx'
    assert sha(kmx)==data['kmx_sha256']
    N=3133452;u=0;parts=[]
    partfile=path/'measurement_proof.json'
    block=205000 if data['operations']>100000 else 320000 if data['operations']>75000 else 370000 if data['operations']>40000 else 650000
    orig=q.legal_rows
    for start in range(1,N+1,block):
        assert u+1==start
        u=min(start+block-1,N)
        q.legal_rows=lambda:np.arange(start,u+1,dtype=np.int64)
        print(path.name,start,u,flush=True)
        branches.proof(kmx)
        p=json.loads(partfile.read_text())
        assert p['kmx_sha256']==data['kmx_sha256'] and p['domain']==u-start+1
        assert p['input_restored'] and p['scratch_clean'] and p['residual_signs']==0
        parts.append(dict(first=start,last=u,**p))
        gc.collect()
    q.legal_rows=orig
    assert u==N and len(set(t['measurements'] for t in parts))==1
    result=dict(kmx_sha256=data['kmx_sha256'],kmb_sha256=data['kmb_sha256'],qhdl_sha256=sha(q.__file__),branches_sha256=sha(branches.__file__),
                domain=N,measurements=parts[0]['measurements'],assignments_per_batch=parts[0]['assignments_checked'],
                input_restored=True,scratch_clean=True,residual_signs=0,partitions=parts,seconds=time.perf_counter()-t0)
    partfile.write_text(json.dumps(result,indent=2)+'\n')
    print('proof passed',path,result['seconds'],flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:run(B/name)

