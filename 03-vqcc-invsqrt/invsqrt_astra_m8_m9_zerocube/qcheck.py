# SPDX-License-Identifier: Apache-2.0
"""Call the unmodified QHDL library on disjoint row ranges to bound live memory."""
from pathlib import Path
import numpy as np
import sys,json,hashlib,os,gc
root=Path(__file__).resolve().parent
scripts=Path(os.environ.get('QHDL_SCRIPTS',root.parents[2]/'00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
sys.path.insert(0,str(scripts));os.environ['QHDL_WORK']=str(root/'tmp/qhdl')
os.environ['QHDL_INVSQRT_REF_CACHE']=str(root/'tmp/qhdlref.npz')
os.environ['QHDL_OFFICIAL_ROOT']=str(root.parents[1]/'data/official')
os.environ['QHDL_DATASET']=str(root/'tmp/no-dataset')
import qhdl_alloutcome as alloutcome
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(name):
    folder=root/name;parent=folder/'parent.kmx';child=folder/'invsqrt.kmx'
    a,x,m=alloutcome.load(parent,str(root/'tmp'))
    b,y,n=alloutcome.load(child,str(root/'tmp'))
    assert x==y
    pieces=[]
    for z,lo in enumerate(range(1,3133453,515072)):
        hi=min(lo+515072,3133453)
        rows=np.arange(lo,hi,dtype=np.int64)
        print(name,lo,hi-1,flush=True)
        d=alloutcome.check(a,b,x,m,n,rows=rows,seed=1+z*2,log=lambda *x:print(*x,flush=True))
        assert not d['uncovered_targets'] and not d['targets_skipped']
        assert d['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES'
        d.update(x_first=lo,x_last=hi-1)
        pieces.append(d);gc.collect()
    N=sum(d['n_rows'] for d in pieces)
    assert N==3133452
    merged=dict(verdict=pieces[0]['verdict'],n_rows=N,parent=digest(parent)[:12],child=digest(child)[:12],
               targets_skipped=0,uncovered_targets=[],conditioned_targets=pieces[0]['conditioned_targets'],
               library_sha256=digest(alloutcome.__file__),bitsim_sha256=digest(alloutcome.B.__file__),
               batches=pieces)
    (folder/'alloutcome.json').write_text(json.dumps(merged,indent=2)+'\n')
    print(merged['verdict'],N,flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:run(name)
