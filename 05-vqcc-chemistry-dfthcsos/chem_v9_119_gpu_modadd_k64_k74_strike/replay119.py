# SPDX-License-Identifier: Apache-2.0
"""Separate CPU-only raw replay. No training module or packed target imported."""
from common import *
from table import audit
from audit111 import proof
import gc
def label(rec):
    return rec['tag'].split('_')[:3]
def selected():
    grouped={}
    for file in sorted(Path('checkpoints').glob('*.json')):
        rec=json.loads(file.read_text())
        key=tuple(label(rec))
        grouped.setdefault(key,[]).append(rec)
    assert len(grouped)==36
    results=[]
    for key,rs in grouped.items():
        feasible=[a for a in rs if a['lambda_eff']<47.0]
        if not feasible:raise ValueError((key,'missing lambda control'))
        chosen=min(feasible,key=lambda a:a['e2_mHa'])
        results.append(chosen)
    return results
def inputs():
    pins=dict(FCIDUMP=sha(ref.PACKAGED_FCIDUMP),shifts=sha(ref.PACKAGED_FIXED_SHIFTS),checker=sha(dm.__file__),parser=sha(ref.__file__))
    assert pins==dict(FCIDUMP='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd',shifts='7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87',checker='ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8',parser='a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39')
    return pins
def replay(file,raw,continuous=None):
    f,s,beta=fixed()
    digest=sha(file)
    with np.load(file,allow_pickle=False) as archive:z={k:archive[k] for k in archive.files}
    w,e=z['W'],z['tree_edges']
    assert all(np.array_equal(z[k].ravel(),f[k].ravel()) for k in ('H1_I','Hsym_lower'))
    assert w.dtype==np.float64 and np.isfinite(w).all() and e.shape==(75,2)
    o=z['H2_I']-w.sum(1)
    data=dict(file=str(file),sha256=digest,shape=list(w.shape))
    if continuous:
        r,k,mode=label(continuous)
        a,B,pi=z['alpha'],z['B'],z['pi_map']
        assert digest==continuous['sha256']
        assert B.shape==(int(k[1:]),16,75) and w.shape[0]==int(r)
        assert not a[:5].any() and not (pi<0).any() and pi.max()<len(B)
        assert mode==str(z['mode'])
        if mode=='affine':
            bits=(np.arange(5,len(a))[:,None]>>np.arange(7))&1
            assert np.max(abs(a[5:]-bits@z['P']))<1e-12
        if mode.startswith('selective'):
            assert int(z['active'].sum())==int(mode[9:]) and not z['active'][40:].any()
            assert not a[:,z['active']==0].any()
        if mode.startswith('msb'):
            tick=a*(2**int(mode[-1])/(2*np.pi))
            assert abs(tick-np.rint(tick)).max()<1e-11
        ad=np.arange(80,N+np.prod(w.shape[:2]))
        th=np.vstack((z['free4'],B[pi[ad//16],ad%16]+a[ad//16]))
        u=dm.reconstruct_u_vectors((th%(2*np.pi))/np.pi,e)
        diff=float(np.max(abs(z['U'].reshape(-1,N)-u)))
        assert diff<1e-12 and np.max(abs(o-z['offset']))<1.e-12
        assert np.max(abs(z['U1']@z['U1'].T-np.eye(N)))<1.e-12
        v=dm.evaluate_dfthc_vectors(np.vstack((z['U1'],u)),w,o,s,beta,raw,energy_upper=ref.UPPER_ENERGY)
        data.update(tag=continuous['tag'],slot_count=len(np.unique(pi[ad//16]*16+ad%16)),angle_model_checked=True)
    else:
        q=z['angle_words']
        assert int(z['brot'])==7 and q.shape==(N+np.prod(w.shape[:2]),75) and q.max()<128
        q=q.astype('u1')
        u=dm.reconstruct_u_vectors(q[76:].astype(float)/64,e)
        diff=float(np.max(abs(z['U'].reshape(-1,N)-u)))
        assert diff<2e-13
        v=dm.evaluate_dfthc_angle_words(q,w,o,s,beta,raw,brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
        ranks=audit(q)
        data.update(ranks=ranks,words_sha256=hashlib.sha256(q.tobytes()).hexdigest())
        if ranks['pure_columns']==75 and ranks['same_lane_carriers']:
            masks=proof(q)
            data.update(masks=masks,terminal=[j for j in range(1,15) if ranks['M16'][j]<=16 and masks[j]['all_raw_zero']])
    m=dict(e1_mHa=1000*v['error_1'],e2_mHa=1000*v['error_2'],lambda_eff=v['lambda_eff'],E_gap=v['E_gap'],Lambda=v['Lambda'])
    domain=bool(v['gap_in_domain'] and v['E_gap']>3.914898 and v['Lambda']>49)
    if continuous:
        assert all(abs(m[k]-continuous[k])<2e-7 for k in ('e2_mHa','lambda_eff','E_gap','Lambda'))
        assert m['e1_mHa']<1e-6 and domain
        passed=bool(m['e2_mHa']<=16.5 and m['lambda_eff']<=47.05)
    else:
        passed=bool(domain and max(m['e1_mHa'],m['e2_mHa'])<=19.96 and m['lambda_eff']<=46.945)
    assert digest==sha(file) and peak()<=850000000
    print(file.name,passed,m,flush=True)
    return dict(**data,strict_pass=passed,metrics=m,official=v,max_U_difference=diff,peak_bytes=peak())
def main(mode):
    assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    limit(700)
    pins=inputs()
    if mode=='continuous':
        cases=[(Path('checkpoints')/(r['tag']+'.npz'),r) for r in selected()]
    else:
        assert mode=='words'
        cases=[(Path(f),None) for f in json.loads(Path('shortlist.json').read_text())]
    assert cases
    target=Path('replay_'+mode+'.json')
    rows=[]
    raw=ref.load_reference(ref.check_fcidump())
    for item in raw.values():
        if isinstance(item,np.ndarray):item.flags.writeable=False
    for file,rec in cases:
        rows.append(replay(file,raw,rec))
        gc.collect()
        save(target,dict(pins=pins,checks=rows,peak_bytes=peak(),pid=os.getpid(),script_sha256=sha(__file__),mode=mode))
if __name__=='__main__':main(sys.argv[1])


