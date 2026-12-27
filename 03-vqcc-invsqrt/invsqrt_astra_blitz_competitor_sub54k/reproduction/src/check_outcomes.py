# SPDX-License-Identifier: Apache-2.0
"""Run the original qhdl_alloutcome checker over disjoint legal rows to bound peak RAM."""
from pathlib import Path
import sys,os,hashlib,json,gc
import numpy as np
tools=Path(os.environ['QHDL_SCRIPTS'])
sys.path.insert(0,str(tools))
import qhdl_alloutcome as A
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(path,chunk=196608):
    a=path/'parent.kmx'; b=path/'invsqrt.kmx'
    p,x,q=A.load(a,path);c,y,r=A.load(b,path)
    assert x==y
    stats=[]
    for i in range(1,3133453,chunk):
        rows=np.arange(i,min(3133453,i+chunk),dtype=np.int64)
        res=A.check(p,c,x,q,r,rows=rows,rand_runs=2,seed=i)
        assert res['n_rows']==len(rows)
        assert res['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES'
        assert not res['targets_skipped'] and not res['uncovered_targets']
        print('checked',i,int(rows[-1]),res['verdict'],res['seconds'],flush=True)
        stats.append(dict(first=i,last=int(rows[-1]),result=res))
        gc.collect()
    n=sum(s['result']['n_rows'] for s in stats)
    assert n==3133452
    data=dict(parent=digest(a),child=digest(b),tool=digest(A.__file__),
              n_rows=n,verdict=stats[0]['result']['verdict'],batches=stats)
    (path/'alloutcome.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]))

