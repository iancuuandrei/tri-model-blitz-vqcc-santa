# SPDX-License-Identifier: Apache-2.0
"""Audit the archived operations independently with the pure-Python bit-parallel simulator."""
from pathlib import Path
import gzip,json,hashlib,sys,os
if not __debug__:raise RuntimeError('Assertions required')
if sys.platform=='win32':
    from working_set import limit_rss
    limit_rss(1040)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from sym87 import replay,packed
D=Path(__file__).parent.resolve()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    doc=json.loads((D/'proof_best.json').read_text())
    table=D/'best_submission.npz'
    raw=json.loads((D/'independent_best.json').read_text())
    assert sha(table)==doc['table_sha256']==raw['sha256']
    assert raw['passes'] and raw['reference_reparsed'] and not raw['process']['torch_imported']
    assert [r['k'] for r in doc['rows']]==list(range(15))
    q=np.load(table)['angle_words'];assert q.shape==(1473,75) and q.max()<=127
    assert hashlib.sha256(q.tobytes()).hexdigest()==doc['word_sha256']
    total=directed=mutants=0
    for row in doc['rows']:
        f=(D/row['trace']).resolve();assert f.is_relative_to(D) and sha(f)==row['sha256']
        ops=json.loads(gzip.decompress(f.read_bytes()));k=row['k']
        y=[packed(r) for r in q[:,k*5:k*5+5]]
        x=[packed(r) for r in q[:,k*5-5:k*5]] if k else [0]*len(y)
        r=replay(ops,x,y);assert r['ccx']==row['ccx'] and r['qubits']==row['nq']<=128
        assert r['hmr']==row['hmr'] and r['ops']==row['gates'] and r['checked']==2946 and r['z_pow']==0
        total+=r['ccx'];directed+=r['checked']
        def reject(program,expected=None):
            try:replay(program,x,y)
            except ValueError as exc:
                assert expected is None or str(exc)==expected
                return 1
            raise AssertionError('mutation accepted')
        for op,why in [(('X',0),'selection'),(('X',11),'word'),(('X',46),'scratch'),(('Z',0,0),'phase')]:
            mutants+=reject(ops+[op],why)
        for tag in ('CCX','CZ'):
            j=next(i for i,g in enumerate(ops) if g[0]==tag and g[1]<11 and g[2]<11)
            mutants+=reject(ops[:j]+ops[j+1:])
    assert directed==44190 and mutants==90 and total==doc['ccx']
    assert raw['official']['lambda_eff']*405*(6439+2*total)==doc['projected_score']
    print('Archive replay OK',directed,mutants,total,doc['projected_score'],sha(table))
if __name__=='__main__':main()

