# SPDX-License-Identifier: Apache-2.0
"""Independent raw replay, including shift, decoder and coefficient checks."""
import guard135
from raw_check import resource,cp
from common import *
from shared_residue import parity
from table import audit
def check(files):
    pins=json.loads((ROOT/'raw_replay.json').read_text())['inputs']
    paths=dict(FCIDUMP=ref.check_fcidump(),shifts=ref.PACKAGED_FIXED_SHIFTS,checker=dm.__file__,parser=ref.__file__,costs=cp.__file__)
    assert pins=={k:sha(v) for k,v in paths.items()}
    raw=ref.load_reference(paths['FCIDUMP'])
    for a in raw.values():
        if isinstance(a,np.ndarray):a.flags.writeable=False
    f=ref.load_fixed_shifts()
    s=dm.symmetric_from_lower(f['Hsym_lower'],76).astype(float)
    beta=float(f['H1_I'].item())-.5*np.trace(s)
    for path in files:
        path=Path(path)
        assert path.resolve().is_relative_to(ROOT/'exports')
        z=ref.load_factorization(path)
        for k in ('H1_I','Hsym_lower'):assert np.array_equal(z[k].ravel(),f[k].ravel())
        w=z['W']
        with np.load(path) as a:
            q,e=a['angle_words'],a['tree_edges']
            assert int(a['brot'])==7 and not np.any(parity(q))
        u=dm.reconstruct_u_vectors(q[76:]/64,e).reshape(*w.shape[:2],76)
        u/=np.linalg.norm(u,axis=2,keepdims=True)
        diff=float(np.max(abs(z['U']-u)))
        assert diff<1.e-12
        if path.stem.startswith('D24_k2'):
            with np.load('inputs/D24_k2.npz') as src:
                assert np.array_equal(q[:,55:],src['x'][:,55:].astype(int)%128)
                assert np.array_equal(e,src['edges'])
        m=dm.evaluate_dfthc_angle_words(q,w,z['H2_I']-w.sum(1),s,beta,raw,brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
        passed=bool(m['gap_in_domain'] and max(m['error_1'],m['error_2'])<=.020 and m['Lambda']>49 and m['E_gap']>3.914898)
        record=dict(name=path.stem,sha256=sha(path),shape=list(w.shape),inputs=pins,U_diff=diff,zero_carrier=True,ranks=audit(q)['M16'],
            e1_mHa=1000*float(m['error_1']),e2_mHa=1000*float(m['error_2']),chemistry_pass=passed,
            metrics={k:bool(v) if k=='gap_in_domain' else float(v) for k,v in m.items()},
            resources=resource(w.shape,m['lambda_eff']),rss_peak=peak())
        save('receipts/'+path.stem+'.raw.json',record)
        log('raw',name=path.stem,e1=record['e1_mHa'],e2=record['e2_mHa'],passed=passed,**record['metrics'])
if __name__=='__main__':check(sys.argv[1:])

