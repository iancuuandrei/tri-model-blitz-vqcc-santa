# SPDX-License-Identifier: Apache-2.0
"""Check all differences vs the upstream numerical input, including
the pre-rotation support at every tree edge and every changed word."""
from linear import *
from chem import decode,step
import hashlib
def run(path):
    p=Path('inherited/public.npz')
    q=Path('inherited/guarded.npz')
    z=Path(path)/'factor.npz'
    source,guarded,final=[dict(np.load(f))for f in [p,q,z]]
    def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
    assert digest(p)=='ac97465f1d42cd5301387d7b5345e9bd3146bc2c69321536fecd3b73b460f8ba'
    assert digest(q)=='aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8'
    assert set(guarded)==set(source)==set(final)
    for k in ('angle_words','tree_edges'):assert np.array_equal(source[k],guarded[k])
    for k in guarded:
        if k!='angle_words':assert np.array_equal(final[k],guarded[k])
    a,b=guarded['angle_words'],final['angle_words'];tree=guarded['tree_edges']
    assert a.shape==b.shape==(1219,75) and 0<=b.min() and b.max()<128
    d=deadmask(a,tree)
    assert d.sum()==2315 and np.array_equal(d,deadmask(b,tree)) and not ((a!=b)&~d).any()
    # Independent structural propagation with no trigonometric tolerances.
    true={0:np.ones(len(a),bool)}
    for j,(u,v) in enumerate(tree):
        assert u in true and v not in true
        assert np.array_equal(true[u],~d[:,j])
        assert np.array_equal(a[true[u],j],b[true[u],j])
        true[v]=true[u] & (b[:,j]%64!=0)
        true[u]=true[u] & (b[:,j]%64!=32)
    assert len(true)==76
    err=float(np.max(abs(decode(a*step,tree)-decode(b*step,tree))))
    assert err<1.e-13
    rec=dict(public_sha=digest(p),guarded_sha=digest(q),factor_sha=digest(z),
        max_abs_difference_public_guarded={k:float(np.max(abs(source[k]-guarded[k]))) for k in source},
        dead=int(d.sum()),edited=int((a!=b).sum()),edited_live=0,max_decoded_difference=err,
        per_loader_edits=(a!=b).reshape(1219,15,5).sum(axis=(0,2)).tolist())
    print(rec)
    Path('provenance.json').write_text(json.dumps(rec,indent=2)+'\n')
if __name__=='__main__':run(sys.argv[1])
