# SPDX-License-Identifier: Apache-2.0
import guard140 as guard
from raw_check import *
from table import audit
pins=json.loads((ROOT/'raw_replay.json').read_text())['inputs']
paths=dict(FCIDUMP=ref.check_fcidump(),shifts=ref.PACKAGED_FIXED_SHIFTS,checker=dm.__file__,parser=ref.__file__,costs=cp.__file__)
assert pins=={k:sha(v) for k,v in paths.items()}
raw=ref.load_reference(paths['FCIDUMP'])
f=ref.load_fixed_shifts()
s=dm.symmetric_from_lower(f['Hsym_lower'],76).astype(float)
beta=float(f['H1_I'].item())-.5*np.trace(s)
for arg in sys.argv[1:]:
    path=guard.ensure_clean_path(arg)
    assert path.is_relative_to(ROOT)
    with np.load(path,allow_pickle=False) as z:
        q,e,w=z['angle_words'],z['tree_edges'],z['W']
        assert int(z['brot'])==7
        u=dm.reconstruct_u_vectors(q[76:].astype(float)/64,e).reshape(*w.shape[:2],76)
        u/=np.linalg.norm(u,axis=2,keepdims=True)
        diff=float(np.max(abs(z['U']-u)))
        assert diff<1e-11
        if path.parent.name=='inputs':assert sha(path)==json.loads(path.with_suffix('.json').read_text())['sha256']
        m=dm.evaluate_dfthc_angle_words(q,w,z['H2_I']-w.sum(1),s,beta,raw,brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
    passed=bool(m['gap_in_domain'] and max(m['error_1'],m['error_2'])<=.020 and m['Lambda']>49 and m['E_gap']>3.914898)
    rec=dict(name=path.stem,sha256=sha(path),shape=list(w.shape),inputs=pins,U_diff=diff,ranks=audit(q.astype('u1'))['M16'],
        e1_mHa=1000*float(m['error_1']),e2_mHa=1000*float(m['error_2']),chemistry_pass=passed,
        metrics={k:bool(v) if k=='gap_in_domain' else float(v) for k,v in m.items()},
        resources=resource(w.shape,m['lambda_eff']),rss_peak=guard.peak_rss_bytes())
    save('receipts/'+path.stem+'.raw.json',rec)
    print(json.dumps(rec),flush=True)
