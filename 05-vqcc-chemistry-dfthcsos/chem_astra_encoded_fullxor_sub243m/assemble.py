# SPDX-License-Identifier: Apache-2.0
"""Select only whole coupled runs. Never splice loaders across incompatible deltas."""
from pathlib import Path
import numpy as np
from chem import decode,step
from synth import deadmask,CODED
import hashlib,json,sys
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def assemble(dest,runs,shape='guarded.npz'):
    dest=Path(dest);dest.mkdir(exist_ok=True)
    pack=dict(np.load(shape))
    W=pack['angle_words']
    original=W.copy();e=pack['tree_edges'];dead=deadmask(W,e)
    dirs=[Path(p) for p in runs]
    reports={p:{t['k']:t for t in json.loads((p/'report.json').read_text())} for p in dirs}
    records=[];span=[]
    for group in [[0],[1],[2,3,4],[5],[6],[7],[8,9,10],[11],[12,13,14]]:
        opts=[]
        for d in dirs:
            if not all(k in reports[d] for k in group):continue
            opts.append((sum(reports[d][k]['ccx'] for k in group),d))
        price,d=min(opts)
        fact=d/'factor.npz'
        if fact.exists():
            x=np.load(fact)['angle_words']
            a=5*group[0];b=5*(group[-1]+1)
            assert np.array_equal(x[:,a-5:a],original[:,a-5:a])
            assert b==75 or np.array_equal(x[:,b-5:b],original[:,b-5:b])
            W[:,a:b]=x[:,a:b]
        span.append(dict(group=group,folder=str(d),ccx=price))
        for k in group:
            fn=f'angle_k_{k}.plan';r=reports[d][k]
            txt=(d/fn).read_text()
            assert r['ccx']==sum(s.startswith('s ') for s in txt.splitlines())
            (dest/fn).write_bytes(txt.encode('utf-8'))
            records.append(dict(**r,folder=str(d),plan_sha256=sha(dest/fn)))
    assert np.all((W==original)|dead)
    u=decode(W*step,e);v=decode(original*step,e)
    err=float(np.max(abs(u-v)))
    assert err<1.e-13
    np.savez(dest/'factor.npz',**pack)
    # All real numerical factors and the tree are unchanged.
    assert sorted(k['k'] for k in records)==list(range(15))
    report=dict(parent_numerical_sha256=sha(shape),changed_dead_words=int((W!=original).sum()),
        live_words_changed=int(((W!=original)&~dead).sum()),max_abs_decoded_change=err,
        ccx_per_pass=sum(r['ccx'] for r in records),spans=span,plans=records)
    (dest/'plan.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['ccx_per_pass'],[r['ccx'] for r in records],report['changed_dead_words'],err,flush=True)
if __name__=='__main__':assemble(sys.argv[1],sys.argv[2:])
