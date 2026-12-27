# SPDX-License-Identifier: Apache-2.0
"""Stream unmodified qhdl_alloutcome.check over disjoint legal-row batches."""
from pathlib import Path
import gc, json, os, sys, time, resource
sys.path.insert(0,sys.argv[1])
import qhdl_alloutcome as Q

def test(folder):
    a=folder/'parent.kmx'
    b=folder/'invsqrt.kmx'
    ops1,x1,n1=Q.load(str(a),os.environ['TMPDIR'])
    ops2,x2,n2=Q.load(str(b),os.environ['TMPDIR'])
    assert x1==x2
    rows=Q.B.legal_rows()
    assert len(rows)==3133452 and rows[0]==1 and rows[-1]==3133452
    details=[]
    for i in range(0,len(rows),786432):
        sub=rows[i:i+786432]
        r=Q.check(ops1,ops2,x1,n1,n2,rows=sub,max_targets=60,rand_runs=2,seed=1+i)
        assert r['n_rows']==len(sub) and r['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES',r
        assert not r['uncovered_targets'] and not r['targets_skipped']
        r.update(first_x=int(sub[0]),last_x=int(sub[-1]))
        print('activation',int(sub[0]),int(sub[-1]),r['conditioned_targets'],r['seconds'],flush=True)
        details.append(r);gc.collect()
    assert sum(r['n_rows'] for r in details)==len(rows)
    assert len(set(r['conditioned_targets'] for r in details))==1
    d=dict(parent=Q.sha12(a),child=Q.sha12(b),verdict=details[0]['verdict'],n_rows=len(rows),
           targets_skipped=0,uncovered_targets=[],conditioned_targets=details[0]['conditioned_targets'],
           tool_sha256=__import__('hashlib').sha256(Path(Q.__file__).read_bytes()).hexdigest(),
           batches=details,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    assert d['peak_rss_kib']<2**21
    (folder/'alloutcome.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d['verdict'],d['n_rows'],d['peak_rss_kib'],flush=True)
test(Path(sys.argv[2]))
