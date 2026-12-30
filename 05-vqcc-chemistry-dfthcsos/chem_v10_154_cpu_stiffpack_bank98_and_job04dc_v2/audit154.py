# SPDX-License-Identifier: Apache-2.0
"""Fresh unmodified Windows verifier parse. Check every best record and every pass."""
from local154 import *
m,engine=init()
np=m.np
# The external Kickmix wheel directory used by the official Windows Chemistry replay.
sys.path.append(str(root.parent.parent/'00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/_km'))
from dfthcsos.verify import passes_accuracy
raw=m.ref.load_reference(m.ref.check_fcidump())
assert m.sha(m.ref.PACKAGED_FCIDUMP)=='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd'
def replay(path):
 q,e,w,hi=m.load_state(path)
 with np.load(path,allow_pickle=False) as z:
    assert np.max(abs(m.decode(q[76:],e)-z['U'].reshape(-1,76)))<1e-13
 v=m.dm.evaluate_dfthc_angle_words(q,w,hi-w.sum(1),m.S,m.beta,raw,brot=7,tree_edges=e,energy_upper=m.ref.UPPER_ENERGY)
 assert 'torch' not in sys.modules
 return dict(passes=bool(passes_accuracy(v)),e1_mHa=1000*float(v['error_1']),e2_mHa=1000*float(v['error_2']),E_gap=float(v['E_gap']),Lambda=float(v['Lambda']),lambda_eff=float(v['lambda_eff']),sha256=m.sha(path))
out=dict(checker=str(m.dm.__file__),hash=m.sha(m.dm.__file__),FCIDUMP=m.sha(m.ref.PACKAGED_FCIDUMP),runs={})
for parent in ('strike','paired','extra'):
 for path in sorted(Path(parent).glob('*/record.json')):
    rec=m.json_at(path)
    if not rec.get('complete'):continue
    print(path,flush=True)
    spec=rec['spec']
    assert m.sha(Path(rec['source']))==rec['source_hash']
    results={}
    basis=None
    for stage,row in rec['stages'].items():
        file=path.parent/(stage+'.npz')
        assert row['sha256']==m.sha(file)
        state=m.load_state(file)
        q,e,w,hi=state
        assert m.audit(q,spec)==row['layout']
        if stage=='basis147':basis=q
        if stage.startswith('fixed147_'):assert np.array_equal(q,basis)
        if stage==rec['best'] or row['metrics']['passes']:
            v=replay(file)
            assert all(v[k]==row['metrics'][k] for k in ('passes','e1_mHa','e2_mHa','E_gap','Lambda','lambda_eff'))
            results[stage]=v
            print(stage,v,flush=True)
    assert basis is not None
    out['runs'][path.parent.as_posix()]=results
    m.write_json(here/'audit.json',out)
out['peak_rss_bytes']=peak()
out['status']='PASS'
m.write_json(here/'audit.json',out)


