# SPDX-License-Identifier: Apache-2.0
"""Fresh final audit. Read-only and independent of the fit checkpoint metrics."""
import guard135
from common import *
from table import audit
from shared_residue import parity
from raw_check import cp
from project135 import columns
import csv
pins=json.loads((ROOT/'raw_replay.json').read_text())['inputs']
paths=dict(FCIDUMP=ref.check_fcidump(),shifts=ref.PACKAGED_FIXED_SHIFTS,checker=dm.__file__,parser=ref.__file__,costs=cp.__file__)
assert pins=={k:sha(v) for k,v in paths.items()}
raw=ref.load_reference(paths['FCIDUMP'])
for a in raw.values():
    if isinstance(a,np.ndarray):a.flags.writeable=False
f=ref.load_fixed_shifts()
s=dm.symmetric_from_lower(f['Hsym_lower'],76).astype(float)
beta=float(f['H1_I'].item())-.5*np.trace(s)
verified=[]
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def bits(path):
    with np.load(path) as a:return a['angle_words'],a['tree_edges']
for path in sorted(Path('exports').glob('*.npz')):
    tag=path.stem
    r=read('receipts/'+tag+'.raw.json')
    assert r['inputs']==pins and sha(path)==r['sha256']
    z=ref.load_factorization(path)
    q,e=bits(path)
    w=z['W']
    assert q.shape==(N+w.shape[0]*w.shape[1],N-1)
    assert not parity(q).any() and audit(q)['M16']==r['ranks']
    for k in ('H1_I','Hsym_lower'):assert np.array_equal(z[k].ravel(),f[k].ravel())
    with np.load(path) as a:assert int(a['brot'])==7
    u=dm.reconstruct_u_vectors(q[76:]/64,e).reshape(*w.shape[:2],76)
    u/=np.linalg.norm(u,axis=2,keepdims=True)
    assert np.max(abs(z['U']-u))<1e-12
    m=dm.evaluate_dfthc_angle_words(q,w,z['H2_I']-w.sum(1),s,beta,raw,brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
    passed=bool(max(m['error_1'],m['error_2'])<=.020 and m['gap_in_domain'] and m['Lambda']>49 and m['E_gap']>3.914898)
    assert passed==r['chemistry_pass']
    dev=max(abs(float(v)-r['metrics'][k]) for k,v in m.items())
    assert dev<1e-8
    fixed=0
    if tag.startswith('flex_'):
        meta=read('receipts/'+tag+'.fit.json')
        source=meta['info']['source']
        aa,ee=bits('exports/'+source+'.npz')
        j=int(tag.rsplit('_b',1)[1].split('_')[0])
        assert read('receipts/'+source+'.raw.json')['chemistry_pass']
        mask=columns({int(i):v for i,v in meta['layout'].items() if int(i)!=j})
        assert np.array_equal(aa[:,mask],q[:,mask]) and np.array_equal(ee[mask],e[mask])
        fixed=int(mask.sum())
    record=dict(name=tag,sha256=r['sha256'],pass_raw=passed,metric_deviation=dev,unchanged_prior_columns=fixed,e1=1000*float(m['error_1']),e2=1000*float(m['error_2']),lam=float(m['lambda_eff']))
    verified.append(record)
    print(tag,passed,dev,fixed,flush=True)
assert len(verified)==len(list(Path('receipts').glob('*.raw.json')))
for path in Path('receipts').glob('*.continuous.json'):
    r=read(path)
    assert sha(r['source'])==r['sha256'] and sha(Path('inputs')/(r['name']+'.npz'))==r['sha256']
    assert r['eligible']==(r['e_c_mHa']<=r['gate'])
save('receipts/independent.json',dict(verified=verified,count=len(verified),passing=sum(v['pass_raw'] for v in verified),rss_peak=peak(),pins=pins))
print('done',len(verified),peak(),flush=True)

