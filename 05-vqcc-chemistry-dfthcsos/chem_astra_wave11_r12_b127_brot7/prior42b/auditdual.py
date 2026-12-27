# SPDX-License-Identifier: Apache-2.0
"""Check word edits, the two-body representation and fixed-table rank obstruction."""
from planes import *
from symmetry import symmetry,decode_words
from archive import dump,sha
def audit(source,name):
    x=dict(np.load(source));z=dict(np.load(Path(name)/'submission.npz'));fixed,_=symmetry(source)
    w=z['angle_words'];orig=x['angle_words']
    assert set(x)==set(z) and all(z[k].dtype==v.dtype and np.array_equal(v,z[k])for k,v in x.items()if k!='angle_words')
    dead=deadmask(orig,x['tree_edges'])
    assert np.array_equal(deadmask(w,x['tree_edges']),dead)
    changed=(w!=fixed['angle_words'])
    assert not np.any(changed&~dead)
    u=decode_words(x);v=decode_words(z)
    residual=np.minimum(abs(u-v).max(axis=1),abs(u+v).max(axis=1))
    assert residual.max()<1e-14
    ranks=[]
    for k in range(15):
        if k in CODED:
            t=Dataset(w,k)
            high=[a for col in t.X for a in col]
            lowrows=[v for col in t.X for v in transpose(col)]
            rank=len(span(high));lowrank=len(span(lowrows))
            need=len(span([h&U for h in HB]+high))-len(span([h&U for h in HB]))
            r=dict(k=k,mixed_directions=t.b,complete_high_rank=rank,low_rank=lowrank,high_nonlinear=need)
        else:
            from relation import data
            rr,_=data(k,w);N=(1<<151)-1
            ah=[(a>>1)&N for a in FREE[1:]]
            high=[sum(((r>>j)&1)<<i for i,r in enumerate(rr[:-1]))for j in range(210)]
            r=dict(k=k,complete_high_rank=len(span(high)),high_nonlinear=len(span(ah+high))-len(span(ah)))
        ranks.append(r)
    result=dict(numerical_sha256=sha(source),submission_sha256=sha(Path(name)/'submission.npz'),
            unchanged_nonword_arrays=sorted(k for k in z if k!='angle_words'),dead_count=int(dead.sum()),
            edits_after_gauge=int(changed.sum()),outside_dead=int((changed&~dead).sum()),sign_changes=int((fixed['angle_words']!=orig).sum()),
            maximum_vector_deviation=float(residual.max()),ranks=ranks)
    print(result,flush=True);dump(name+'.audit.json',result)
if __name__=='__main__':audit(*sys.argv[1:])