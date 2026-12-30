"""Invoke unmodified QHDL check on disjoint complete ranges. Avoid holding simultaneous multi-GB measurement histories."""
import gc,json,hashlib,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[1])
import qhdl_alloutcome as q
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
raw,final=sys.argv[2:4]
dest=Path("evidence/activation");dest.mkdir(parents=True,exist_ok=True)
o1,x1,n1=q.load(raw,dest/"kmx")
o2,x2,n2=q.load(final,dest/"kmx")
assert x1==x2
xs=q.B.legal_rows()
assert len(xs)==3133452 and np.array_equal(xs,np.arange(1,3133453))
res=[]
for ix,rows in enumerate(np.array_split(xs,8)):
    out=dest/f'part_{ix:02d}.json'
    if out.exists():
        r=json.loads(out.read_text());assert r['parent']==sha(raw) and r['child']==sha(final)
    else:
        r=q.check(o1,o2,x1,n1,n2,rows=rows,max_targets=60,rand_runs=2,log=lambda *s:print(*s,flush=True))
        r.update(parent=sha(raw),child=sha(final),lo=int(rows[0]),hi=int(rows[-1]))
        out.write_text(json.dumps(r,indent=2))
    print('part',ix,r['lo'],r['hi'],r['verdict'],flush=True)
    assert r['n_rows']==len(rows) and r['lo']==rows[0] and r['hi']==rows[-1]
    assert r['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES' and not r['targets_skipped'] and not r['uncovered_targets']
    res.append(r)
    gc.collect()
summary=dict(parent=sha(raw),child=sha(final),verdict=res[0]['verdict'],tier=res[0]['tier'],
    n_rows=sum(r['n_rows'] for r in res),parts=len(res),runs_per_part=len(res[0]['runs']),
    conditioned_targets=res[0]['conditioned_targets'],seconds=sum(r['seconds'] for r in res),
    targets_skipped=0,uncovered_targets=[])
Path('evidence/alloutcome.json').write_text(json.dumps(summary,indent=2))
print(summary)
