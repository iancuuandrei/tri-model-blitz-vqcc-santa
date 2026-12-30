# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss,peak_rss
limit_rss(202)
from common import *
from raw_check import cp,resource
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
pins=json.loads((ROOT/'raw_replay.json').read_text())['inputs']
paths=dict(FCIDUMP=ref.check_fcidump(),shifts=ref.PACKAGED_FIXED_SHIFTS,checker=dm.__file__,parser=ref.__file__,costs=cp.__file__)
assert pins=={k:sha(v) for k,v in paths.items()}
f=ref.load_fixed_shifts()
s=dm.symmetric_from_lower(f['Hsym_lower'],76).astype(float)
beta=float(f['H1_I'].item())-.5*np.trace(s)
raw=ref.load_reference(paths['FCIDUMP'])
for name in sys.argv[1:]:
 path=Path(name)
 with np.load(path,allow_pickle=False) as z:
    if 'angle_words' in z:
        w=z['W'];q=z['angle_words'];e=z['tree_edges']
        assert int(z['brot'])==7 and (q>=0).all() and (q<=127).all()
        for k in ('H1_I','Hsym_lower'):assert np.array_equal(z[k].ravel(),f[k].ravel())
        vec=dm.reconstruct_u_vectors(q[76:]/64,e).reshape(*w.shape[:2],N)
        vec/=np.linalg.norm(vec,axis=-1,keepdims=True)
        assert np.max(np.abs(vec-z['U']))<1e-12
        assert np.max(np.abs(vec-ref.load_factorization(path)['U']))<1e-12
        m=dm.evaluate_dfthc_angle_words(q,w,z['H2_I']-w.sum(1),s,beta,raw,brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
        kind='7-bit'
    else:
        if 'tie' in z:
            assert sha(path)=='c3244ad24ebf0a97c574eb59e4a854fe601c0d148c3c957f95097c7372c332fe'
            u,w,o,one=z['u'][z['tie']],z['w'],z['o'],z['one']
        else:
            u,w,o=z['U'],z['W'],z['H2_I']
            X=dm.reconstruct_x(u,w)
            H=dm.build_h1_prime(raw['oei']-.5*np.einsum('prrq->pq',raw['tei']),s,beta,raw['electrons'],o,X)
            one=np.linalg.eigh(H)[1].T
        m=dm.evaluate_dfthc_vectors(np.vstack([one,u.reshape(-1,N)]),w,o,s,beta,raw,energy_upper=ref.UPPER_ENERGY)
        kind='continuous'
        if 'tie' in z:
            assert abs(1000*m['error_2']-12.759001548475451)<1e-8
            np.savez('inputs/warm.npz',U=u,W=w,H2_I=o)
 passed=bool(kind=='7-bit' and m['gap_in_domain'] and max(m['error_1'],m['error_2'])<=.020 and m['Lambda']>49 and m['E_gap']>3.914898)
 rec=dict(name=path.stem,path=name,sha256=sha(path),kind=kind,shape=list(w.shape),inputs=pins,e1_mHa=1000*float(m['error_1']),e2_mHa=1000*float(m['error_2']),chemistry_pass=passed,metrics={k:bool(v) if k=='gap_in_domain' else float(v) for k,v in m.items()},resources=resource(w.shape,m['lambda_eff']),rss_peak=peak_rss())
 assert peak_rss()<=240000000
 save('receipts/'+path.stem+'.raw.json',rec)
 print(json.dumps(rec),flush=True)

